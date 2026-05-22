"""
Custom CTC Writer for short-read iterative labeling.
Extends bonito v1.1.0 CTCWriter with positional quantile filtering for 3-step sampling.
"""

import sys
import os
import numpy as np
import pandas as pd
from os.path import realpath, dirname

import mappy
from pysam import AlignedSegment
from bonito.io import (
    CTCWriter, sam_record, summary_row, summary_file, CSVLogger
)
from bonito.util import mean_qscore_from_qstring


class RejectCounter(dict):
    """Used to count reasons for rejection"""
    def __call__(self, reject_condition, condition_name):
        if reject_condition:
            self[condition_name] = self.get(condition_name, 0) + 1
        return reject_condition


class srCTCWriter(CTCWriter):
    """
    Extended CTC writer with positional quantile filtering for 3-step sampling.

    Additional parameters:
      - start_quantile: keep reads where mapping.r_st/ctg_len <= start_quantile (5' end sampling)
      - end_quantile:   keep reads where mapping.r_en/ctg_len >= end_quantile   (3' end sampling)

    When neither --sr nor --chemo is set, defaults (start_quantile=1, end_quantile=0)
    effectively disable positional filtering.
    """

    def __init__(
            self, mode, iterator, aligner, fd=sys.stdout, min_coverage=0.90,
            min_accuracy=0.99, start_quantile=1, end_quantile=0,
            ref_fn=None, groups=None, group_key=None,
            min_qscore=None, rna=False
    ):
        self.start_quantile = start_quantile
        self.end_quantile = end_quantile
        super().__init__(
            mode, iterator, aligner, fd=fd, min_coverage=min_coverage,
            min_accuracy=min_accuracy, ref_fn=ref_fn, groups=groups,
            group_key=group_key, min_qscore=min_qscore, rna=rna
        )

    def run(self):

        chunks = []
        targets = []
        lengths = []
        reject_counter = RejectCounter()

        with CSVLogger(summary_file(), sep='\t') as summary:
            for read, ctc_data in self.iterator:

                seq = ctc_data['sequence']
                qstring = ctc_data['qstring']
                mean_qscore = ctc_data.get('mean_qscore', mean_qscore_from_qstring(qstring))
                mapping = ctc_data.get('mapping', False)

                self.log.append((read.read_id, len(read.signal)))
                if reject_counter(mean_qscore < self.min_qscore, 'low_qscore'): continue
                if reject_counter(len(seq) == 0, 'zerolen_sequence'): continue
                if reject_counter(mapping is None, 'no_mapping'): continue

                cov = (mapping.q_en - mapping.q_st) / len(seq)
                acc = mapping.mlen / mapping.blen
                refseq = self.aligner.seq(mapping.ctg, mapping.r_st, mapping.r_en)

                if reject_counter(acc < self.min_accuracy, f'low_accuracy{self.min_accuracy:.2f}'): continue
                if reject_counter(cov < self.min_coverage, f'low_coverage{self.min_coverage:.2f}'): continue
                if reject_counter(mapping.r_en / mapping.ctg_len < self.end_quantile,
                                  f'stop_before_{self.end_quantile*100:.0f}pct'): continue
                if reject_counter(mapping.r_st / mapping.ctg_len > self.start_quantile,
                                  f'start_after_{self.start_quantile*100:.0f}pct'): continue

                self.output.write(
                    AlignedSegment.fromstring(
                        sam_record(read.read_id, seq, qstring, mapping),
                        self.output.header
                    )
                )
                summary.append(summary_row(read, len(seq), mean_qscore, alignment=mapping))

                if mapping.strand == -1:
                    refseq = mappy.revcomp(refseq)

                target = [int(x) for x in refseq.translate({65: '1', 67: '2', 71: '3', 84: '4'})]
                # RNA basecall already reversed. Flip back to signal-oriented for training.
                targets.append(target[::-1] if self.rna else target)
                chunks.append(read.signal)
                lengths.append(len(target))

        if len(chunks) == 0:
            sys.stderr.write("> no suitable ctc data to write\n")
            for condition_name, count in reject_counter.items():
                sys.stderr.write(f" - {condition_name}: {count}\n")
            return

        chunks = np.array(chunks, dtype=np.float16)
        targets_ = np.zeros((chunks.shape[0], max(lengths)), dtype=np.uint8)
        for idx, target in enumerate(targets):
            targets_[idx, :len(target)] = target
        lengths = np.array(lengths, dtype=np.uint16)

        from bonito.io import typical_indices
        indices = np.random.permutation(typical_indices(lengths))

        chunks = chunks[indices]
        targets_ = targets_[indices]
        lengths = lengths[indices]

        summary_df = pd.read_csv(summary_file(), sep='\t')
        summary_df.iloc[indices].to_csv(summary_file(), sep='\t', index=False)

        output_directory = '.' if sys.stdout.isatty() else dirname(realpath('/dev/fd/1'))
        np.save(os.path.join(output_directory, "chunks.npy"), chunks)
        np.save(os.path.join(output_directory, "references.npy"), targets_)
        np.save(os.path.join(output_directory, "reference_lengths.npy"), lengths)

        sys.stderr.write("> Chunks rejected from training data:\n")
        for condition_name, count in reject_counter.items():
            sys.stderr.write(f" - {condition_name}: {count}\n")
        sys.stderr.write(f"> written ctc training data to {output_directory}\n")
        sys.stderr.write("  - chunks.npy with shape (%s)\n" % ','.join(map(str, chunks.shape)))
        sys.stderr.write("  - references.npy with shape (%s)\n" % ','.join(map(str, targets_.shape)))
        sys.stderr.write("  - reference_lengths.npy shape (%s)\n" % ','.join(map(str, lengths.shape)))

    def stop(self):
        self.join()
