import sys

import pandas as pd

from tests.ssakg_bits_comparison import table_symbols_sequences
from pyprind import ProgBar

def rotate_table(table):
    table = table.rename(columns=int).rename_axis(columns="stored sequences")
    return table.stack(future_stack=True).unstack("algorithm")[["sorted", "elapsed"]]

def ssakg_benchmark_table(numbers_of_run: int, symbols_list: list[int], number_of_sequences_list: list[int],
                          context_length,
                          sequence_length=15, unique_elements=False,
                          show_progress=False, bit_based=True) -> tuple[pd.DataFrame, str]:
    if numbers_of_run <= 0:
        numbers_of_run = 1

    if show_progress:
        bar = ProgBar(numbers_of_run, stream=sys.stdout, title="ssakg test progress", bar_char='█')
    else:
        bar = None

    caption = ""
    benchmarks = []

    for i in range(numbers_of_run):
        datatable, caption, _ = table_symbols_sequences(symbols_list=symbols_list,
                                                        number_of_sequences_list=number_of_sequences_list,
                                                        context_length=context_length,
                                                        sequence_length=sequence_length,
                                                        unique_elements=unique_elements,
                                                        show_progress=False, bit_based=bit_based)
        benchmarks.append(datatable)

        if bar is not None:
            bar.update()

    runs_data = pd.concat(benchmarks, keys=list(range(numbers_of_run))).round(10)
    groups_of_benchmarks = runs_data.groupby(level=[1, 2], sort=False)

    mean_table = groups_of_benchmarks.mean()
    mean_caption = f"{caption} (mean of {numbers_of_run} runs)"

    std_table = groups_of_benchmarks.std()
    mean_table = mean_table.map("{:.3g}".format) + " ± " + std_table.map("{:.1g}".format)
    mean_table = mean_table.replace("0 ± 0", "0")

    mean_table = rotate_table(mean_table)
    mean_table["sorted"] += "%"
    mean_table["elapsed"] += " s"

    return mean_table, mean_caption


def main():
    no_runs = 2
    no_symbols_list = [2000]
    context_length = 6
    sequence_length = 15
    show_progress = True
    bit_based = True

    number_of_sequences_list = [500, 1500, 2000]

    means_with_std, _ = ssakg_benchmark_table(numbers_of_run=no_runs, symbols_list=no_symbols_list,
                                                               number_of_sequences_list=number_of_sequences_list,
                                                               context_length=context_length,
                                                               sequence_length=sequence_length,
                                                               show_progress=show_progress, bit_based=bit_based)
    print(means_with_std)



if __name__ == "__main__":
    main()
