import sys
from typing import Tuple, Any

import pandas as pd

from tests.ssakg_bits_comparison import table_symbols_sequences, format_table
from pyprind import ProgBar


def ssakg_benchmark_table(numbers_of_run: int, symbols_list: list[int], number_of_sequences_list: list[int],
                          context_length,
                          sequence_length=15, unique_elements=False,
                          show_progress=False, bit_based=True) -> Tuple[pd.DataFrame, str, Any]:
    if numbers_of_run <= 0:
        numbers_of_run = 1

    if show_progress:
        bar = ProgBar(numbers_of_run, stream=sys.stdout, title="ssakg test progress", bar_char='█')
    else:
        bar = None

    for i in range(numbers_of_run):
        datatable, caption, _ = table_symbols_sequences(symbols_list=symbols_list,
                                                        number_of_sequences_list=number_of_sequences_list,
                                                        context_length=context_length,
                                                        sequence_length=sequence_length,
                                                        unique_elements=unique_elements,
                                                        show_progress=False, bit_based=bit_based)
        if bar is not None:
            bar.update()

    formated_table = format_table(datatable)

    return datatable, caption, formated_table


def main():
    no_runs = 10
    no_symbols_list = [2000]
    context_length = 6
    sequence_length = 15
    show_progress = True

    # The bit_based parameter enables bit-based algorithms.
    bit_based = True

    # number_of_sequences_list = [1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 11000, 13000, 15000]
    number_of_sequences_list = [1000, 2000]

    datatable, caption = ssakg_benchmark_table(numbers_of_run=no_runs, symbols_list=no_symbols_list,
                                               number_of_sequences_list=number_of_sequences_list,
                                               context_length=context_length,
                                               sequence_length=sequence_length,
                                               show_progress=show_progress, bit_based=bit_based)
    print(datatable)


if __name__ == "__main__":
    main()
