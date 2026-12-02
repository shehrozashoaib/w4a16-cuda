| kernel | N | sp | us | GB/s | dram% | l2% | l1tex% | issue% | tensor% | SMact% | warps/SM | elig | bankconf ld/st | top stalls | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cuBLAS | 1 | 50 | 103.9 | 896 | 91 | 48 | 20 | 11 | 0 | 96 | 10.9 | 0.13 | 0.0e+00/3.2e+02 | long_scoreboard 14.6, lg_throttle 6.8, wait 1.3 | DRAM |
| dense | 1 | 50 | 105.4 | 886 | 90 | 38 | 11 | 3 | 2 | 97 | 14.8 | 0.04 | 2.9e+01/0.0e+00 | long_scoreboard 90.1, barrier 20.6, wait 1.7 | DRAM |
| cuBLAS | 8 | 50 | 104.3 | 896 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 8.9, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| dense | 8 | 50 | 105.5 | 887 | 90 | 38 | 11 | 3 | 2 | 97 | 14.8 | 0.04 | 3.7e+02/0.0e+00 | long_scoreboard 89.3, barrier 20.1, wait 1.7 | DRAM |
| cuBLAS | 16 | 50 | 104.4 | 896 | 91 | 38 | 16 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| dense | 16 | 50 | 105.8 | 886 | 90 | 38 | 12 | 4 | 5 | 97 | 14.9 | 0.05 | 1.5e+03/0.0e+00 | long_scoreboard 68.5, barrier 16.1, mio_throttle 3.2 | DRAM |
| cuBLAS | 32 | 50 | 110.7 | 848 | 86 | 36 | 19 | 7 | 9 | 97 | 11.3 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 30.0, barrier 9.9, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 50 | 4.1 | 383 | 39 | 17 | 10 | 13 | 0 | 65 | 22.0 | 0.24 | 0.0e+00/0.0e+00 | long_scoreboard 35.5, imc_miss 5.6, wait 2.9 | latency (low occupancy) |
| dense | 32 | 50 | 107.2 | 881 | 90 | 38 | 14 | 6 | 9 | 98 | 14.9 | 0.07 | 6.9e+03/0.0e+00 | long_scoreboard 38.1, barrier 13.0, mio_throttle 8.7 | DRAM |
| cuBLAS | 1 | 50 | 103.6 | 899 | 91 | 48 | 20 | 11 | 0 | 97 | 10.9 | 0.13 | 3.0e+00/3.4e+02 | long_scoreboard 14.7, lg_throttle 6.7, wait 1.3 | DRAM |
| Tiled-CSL | 1 | 50 | 103.7 | 900 | 92 | 39 | 25 | 23 | 2 | 95 | 14.8 | 0.30 | 3.5e+01/5.5e+05 | long_scoreboard 12.4, short_scoreboard 1.2, selected 1.0 | DRAM |
| cuBLAS | 8 | 50 | 103.9 | 898 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| Tiled-CSL | 8 | 50 | 103.8 | 901 | 92 | 39 | 25 | 23 | 2 | 95 | 14.9 | 0.30 | 3.6e+02/5.5e+05 | long_scoreboard 12.4, short_scoreboard 1.2, selected 1.0 | DRAM |
| cuBLAS | 16 | 50 | 104.6 | 894 | 91 | 38 | 16 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| Tiled-CSL | 16 | 50 | 103.8 | 903 | 92 | 39 | 27 | 21 | 5 | 96 | 14.8 | 0.27 | 8.9e+02/5.6e+05 | long_scoreboard 13.6, selected 1.0, wait 0.8 | DRAM |
| cuBLAS | 32 | 50 | 110.6 | 849 | 86 | 36 | 19 | 7 | 9 | 97 | 11.3 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 29.8, barrier 10.2, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 50 | 4.1 | 383 | 39 | 17 | 10 | 12 | 0 | 66 | 22.1 | 0.23 | 0.0e+00/0.0e+00 | long_scoreboard 33.9, imc_miss 5.1, wait 2.9 | latency (low occupancy) |
| Tiled-CSL | 32 | 50 | 106.2 | 889 | 91 | 38 | 29 | 21 | 10 | 96 | 14.8 | 0.27 | 8.2e+03/5.7e+05 | long_scoreboard 12.2, selected 1.0, wait 1.0 | DRAM |
| cuBLAS | 1 | 50 | 103.7 | 897 | 91 | 48 | 20 | 11 | 0 | 96 | 10.9 | 0.13 | 0.0e+00/3.4e+02 | long_scoreboard 14.7, lg_throttle 6.8, wait 1.3 | DRAM |
| Tiled-CSL+reorder | 1 | 50 | 103.8 | 899 | 91 | 38 | 25 | 23 | 2 | 95 | 14.8 | 0.30 | 5.5e+01/1.5e+05 | long_scoreboard 12.3, short_scoreboard 1.2, selected 1.0 | DRAM |
| cuBLAS | 8 | 50 | 104.4 | 897 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| Tiled-CSL+reorder | 8 | 50 | 103.7 | 901 | 92 | 39 | 25 | 23 | 2 | 95 | 14.8 | 0.30 | 3.6e+02/1.5e+05 | long_scoreboard 12.4, short_scoreboard 1.2, selected 1.0 | DRAM |
| cuBLAS | 16 | 50 | 105.0 | 893 | 91 | 38 | 15 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| Tiled-CSL+reorder | 16 | 50 | 104.3 | 900 | 92 | 39 | 27 | 21 | 5 | 96 | 14.8 | 0.26 | 1.3e+03/1.7e+05 | long_scoreboard 13.6, selected 1.0, wait 0.8 | DRAM |
| cuBLAS | 32 | 50 | 111.0 | 845 | 86 | 36 | 19 | 7 | 9 | 97 | 11.3 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 29.9, barrier 10.1, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 50 | 4.2 | 380 | 39 | 17 | 10 | 13 | 0 | 66 | 22.5 | 0.25 | 0.0e+00/0.0e+00 | long_scoreboard 34.8, imc_miss 5.4, wait 2.9 | latency (low occupancy) |
| Tiled-CSL+reorder | 32 | 50 | 105.7 | 893 | 91 | 38 | 30 | 21 | 10 | 96 | 14.8 | 0.27 | 8.3e+03/1.8e+05 | long_scoreboard 12.2, selected 1.0, wait 1.0 | DRAM |
| cuBLAS | 1 | 50 | 103.0 | 904 | 92 | 48 | 20 | 11 | 0 | 97 | 10.9 | 0.13 | 0.0e+00/3.3e+02 | long_scoreboard 14.8, lg_throttle 6.7, wait 1.3 | DRAM |
| bitmap | 1 | 50 | 64.9 | 787 | 80 | 35 | 35 | 26 | 4 | 95 | 7.8 | 0.28 | 1.9e+06/2.9e+04 | long_scoreboard 3.5, wait 1.4, selected 1.0 | DRAM |
| cuBLAS | 8 | 50 | 104.4 | 893 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| bitmap | 8 | 50 | 64.8 | 790 | 80 | 35 | 35 | 25 | 4 | 95 | 7.9 | 0.28 | 1.9e+06/3.0e+04 | long_scoreboard 3.5, wait 1.4, selected 1.0 | DRAM |
| cuBLAS | 16 | 50 | 105.0 | 892 | 91 | 38 | 15 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| bitmap | 16 | 50 | 66.8 | 770 | 78 | 34 | 36 | 25 | 8 | 95 | 7.9 | 0.27 | 1.9e+06/2.8e+04 | long_scoreboard 3.2, wait 1.5, selected 1.0 | DRAM |
| cuBLAS | 32 | 50 | 110.8 | 847 | 86 | 36 | 19 | 7 | 9 | 97 | 11.3 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 30.2, barrier 10.1, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 50 | 4.1 | 383 | 40 | 17 | 10 | 13 | 0 | 65 | 22.2 | 0.25 | 0.0e+00/0.0e+00 | long_scoreboard 35.1, imc_miss 5.4, wait 2.9 | latency (low occupancy) |
| bitmap | 32 | 50 | 68.8 | 758 | 77 | 40 | 39 | 28 | 15 | 96 | 7.9 | 0.32 | 1.9e+06/3.3e+04 | long_scoreboard 2.2, wait 1.3, selected 1.0 | DRAM |
| cuBLAS | 1 | 70 | 103.2 | 902 | 92 | 48 | 20 | 11 | 0 | 97 | 10.9 | 0.13 | 0.0e+00/3.5e+02 | long_scoreboard 14.2, lg_throttle 7.1, barrier 1.4 | DRAM |
| dense | 1 | 70 | 105.2 | 887 | 90 | 38 | 11 | 3 | 2 | 97 | 14.9 | 0.04 | 3.5e+01/0.0e+00 | long_scoreboard 90.3, barrier 20.5, wait 1.7 | DRAM |
| cuBLAS | 8 | 70 | 104.2 | 896 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| dense | 8 | 70 | 105.7 | 884 | 90 | 38 | 11 | 3 | 2 | 96 | 14.9 | 0.04 | 3.0e+02/0.0e+00 | long_scoreboard 88.9, barrier 20.9, wait 1.7 | DRAM |
| cuBLAS | 16 | 70 | 105.1 | 890 | 91 | 38 | 16 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| dense | 16 | 70 | 106.0 | 886 | 90 | 38 | 12 | 4 | 5 | 97 | 14.8 | 0.05 | 1.1e+03/0.0e+00 | long_scoreboard 68.8, barrier 15.5, mio_throttle 3.3 | DRAM |
| cuBLAS | 32 | 70 | 111.9 | 839 | 85 | 36 | 19 | 7 | 9 | 97 | 11.3 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 30.0, barrier 9.6, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 70 | 4.2 | 374 | 39 | 17 | 10 | 12 | 0 | 64 | 22.3 | 0.24 | 0.0e+00/0.0e+00 | long_scoreboard 33.9, imc_miss 6.0, wait 2.9 | latency (low occupancy) |
| dense | 32 | 70 | 107.5 | 878 | 89 | 38 | 14 | 6 | 9 | 97 | 15.0 | 0.07 | 6.9e+03/0.0e+00 | long_scoreboard 36.3, barrier 13.1, mio_throttle 8.7 | DRAM |
| cuBLAS | 1 | 70 | 103.6 | 899 | 92 | 48 | 20 | 11 | 0 | 97 | 10.9 | 0.13 | 0.0e+00/3.2e+02 | long_scoreboard 14.3, lg_throttle 7.0, barrier 1.4 | DRAM |
| Tiled-CSL | 1 | 70 | 60.8 | 894 | 91 | 40 | 44 | 37 | 4 | 95 | 15.4 | 0.48 | 4.7e+01/5.3e+05 | long_scoreboard 7.1, selected 1.0, wait 0.7 | DRAM |
| cuBLAS | 8 | 70 | 104.1 | 897 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 8.9, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| Tiled-CSL | 8 | 70 | 61.5 | 886 | 90 | 39 | 43 | 37 | 4 | 94 | 15.4 | 0.48 | 4.8e+02/5.3e+05 | long_scoreboard 7.1, selected 1.0, barrier 0.7 | DRAM |
| cuBLAS | 16 | 70 | 104.5 | 895 | 91 | 38 | 15 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.6, selected 1.0 | DRAM |
| Tiled-CSL | 16 | 70 | 62.1 | 882 | 90 | 39 | 46 | 35 | 8 | 94 | 15.4 | 0.45 | 1.6e+03/5.4e+05 | long_scoreboard 7.5, selected 1.0, wait 0.8 | DRAM |
| cuBLAS | 32 | 70 | 112.2 | 837 | 85 | 36 | 19 | 7 | 9 | 96 | 11.3 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 30.7, barrier 9.9, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 70 | 4.2 | 377 | 39 | 17 | 10 | 12 | 0 | 65 | 21.8 | 0.23 | 0.0e+00/0.0e+00 | long_scoreboard 33.9, imc_miss 6.1, wait 2.9 | latency (low occupancy) |
| Tiled-CSL | 32 | 70 | 63.1 | 878 | 89 | 39 | 50 | 35 | 17 | 94 | 15.4 | 0.45 | 1.0e+04/5.6e+05 | long_scoreboard 6.7, selected 1.0, wait 1.0 | DRAM |
| cuBLAS | 1 | 70 | 103.8 | 898 | 91 | 48 | 20 | 11 | 0 | 97 | 10.9 | 0.13 | 0.0e+00/3.5e+02 | long_scoreboard 14.2, lg_throttle 7.1, barrier 1.4 | DRAM |
| Tiled-CSL+reorder | 1 | 70 | 60.9 | 894 | 91 | 39 | 43 | 37 | 4 | 95 | 15.3 | 0.48 | 3.8e+01/1.5e+05 | long_scoreboard 6.8, selected 1.0, barrier 0.8 | DRAM |
| cuBLAS | 8 | 70 | 104.3 | 895 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| Tiled-CSL+reorder | 8 | 70 | 62.1 | 878 | 89 | 39 | 43 | 37 | 4 | 94 | 15.3 | 0.48 | 4.0e+02/1.5e+05 | long_scoreboard 7.1, selected 1.0, barrier 0.7 | DRAM |
| cuBLAS | 16 | 70 | 104.8 | 892 | 91 | 38 | 15 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.6, selected 1.0 | DRAM |
| Tiled-CSL+reorder | 16 | 70 | 62.0 | 885 | 90 | 39 | 46 | 35 | 8 | 94 | 15.3 | 0.45 | 1.2e+03/1.6e+05 | long_scoreboard 7.6, selected 1.0, wait 0.8 | DRAM |
| cuBLAS | 32 | 70 | 112.0 | 839 | 85 | 36 | 19 | 7 | 9 | 97 | 11.3 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 30.5, barrier 9.3, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 70 | 4.1 | 389 | 40 | 17 | 10 | 12 | 0 | 65 | 22.3 | 0.23 | 0.0e+00/0.0e+00 | long_scoreboard 34.3, imc_miss 5.3, wait 2.9 | latency (low occupancy) |
| Tiled-CSL+reorder | 32 | 70 | 63.7 | 872 | 89 | 38 | 50 | 35 | 16 | 94 | 15.3 | 0.45 | 1.0e+04/1.8e+05 | long_scoreboard 6.8, selected 1.0, wait 1.0 | DRAM |
| cuBLAS | 1 | 70 | 103.8 | 897 | 91 | 47 | 20 | 11 | 0 | 97 | 10.9 | 0.13 | 1.0e+00/3.2e+02 | long_scoreboard 14.5, lg_throttle 6.9, barrier 1.4 | DRAM |
| bitmap | 1 | 70 | 56.6 | 583 | 59 | 26 | 37 | 29 | 5 | 95 | 7.9 | 0.32 | 1.0e+06/1.8e+04 | long_scoreboard 2.7, wait 1.4, selected 1.0 | latency (low occupancy) |
| cuBLAS | 8 | 70 | 104.1 | 897 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 8.9, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| bitmap | 8 | 70 | 57.1 | 580 | 59 | 26 | 37 | 28 | 5 | 95 | 7.9 | 0.31 | 1.0e+06/1.7e+04 | long_scoreboard 2.7, wait 1.4, selected 1.0 | latency (low occupancy) |
| cuBLAS | 16 | 70 | 104.5 | 894 | 91 | 38 | 15 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| bitmap | 16 | 70 | 59.6 | 561 | 57 | 27 | 38 | 27 | 9 | 95 | 7.9 | 0.30 | 1.0e+06/1.7e+04 | long_scoreboard 2.5, wait 1.5, selected 1.0 | latency (low occupancy) |
| cuBLAS | 32 | 70 | 113.4 | 828 | 84 | 35 | 19 | 7 | 9 | 97 | 11.1 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 30.4, barrier 9.4, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 70 | 4.1 | 383 | 39 | 17 | 10 | 13 | 0 | 66 | 21.8 | 0.24 | 0.0e+00/0.0e+00 | long_scoreboard 35.7, imc_miss 5.4, wait 2.9 | latency (low occupancy) |
| bitmap | 32 | 70 | 62.8 | 542 | 55 | 34 | 41 | 31 | 16 | 95 | 7.9 | 0.35 | 1.0e+06/4.1e+04 | long_scoreboard 1.8, wait 1.3, selected 1.0 | latency (low occupancy) |
| cuBLAS | 1 | 90 | 103.1 | 903 | 92 | 48 | 20 | 11 | 0 | 97 | 10.9 | 0.13 | 1.0e+00/3.4e+02 | long_scoreboard 14.8, lg_throttle 6.7, wait 1.3 | DRAM |
| dense | 1 | 90 | 105.7 | 883 | 90 | 38 | 11 | 3 | 2 | 96 | 14.9 | 0.04 | 4.9e+01/0.0e+00 | long_scoreboard 90.3, barrier 20.5, wait 1.7 | DRAM |
| cuBLAS | 8 | 90 | 104.7 | 891 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 8.9, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| dense | 8 | 90 | 105.7 | 887 | 90 | 38 | 11 | 3 | 2 | 97 | 14.8 | 0.04 | 4.2e+02/0.0e+00 | long_scoreboard 88.2, barrier 19.3, wait 1.7 | DRAM |
| cuBLAS | 16 | 90 | 104.5 | 895 | 91 | 38 | 16 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.1, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| dense | 16 | 90 | 106.2 | 886 | 90 | 38 | 12 | 4 | 5 | 97 | 14.8 | 0.05 | 1.2e+03/0.0e+00 | long_scoreboard 68.5, barrier 15.8, mio_throttle 3.4 | DRAM |
| cuBLAS | 32 | 90 | 110.8 | 848 | 86 | 36 | 19 | 7 | 9 | 97 | 11.2 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 29.0, barrier 10.5, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 90 | 4.2 | 380 | 39 | 17 | 9 | 13 | 0 | 66 | 21.3 | 0.24 | 0.0e+00/0.0e+00 | long_scoreboard 35.8, imc_miss 6.2, wait 2.9 | latency (low occupancy) |
| dense | 32 | 90 | 107.7 | 877 | 89 | 38 | 14 | 6 | 9 | 97 | 14.9 | 0.07 | 8.0e+03/0.0e+00 | long_scoreboard 37.2, barrier 12.9, mio_throttle 8.8 | DRAM |
| cuBLAS | 1 | 90 | 103.0 | 904 | 92 | 48 | 20 | 11 | 0 | 97 | 10.9 | 0.13 | 2.0e+00/3.6e+02 | long_scoreboard 14.7, lg_throttle 6.8, wait 1.3 | DRAM |
| Tiled-CSL | 1 | 90 | 33.2 | 551 | 56 | 24 | 83 | 71 | 8 | 92 | 13.8 | 1.38 | 1.5e+02/3.1e+05 | selected 1.0, not_selected 0.9, math_pipe_throttle 0.7 | L1/issue pipe |
| cuBLAS | 8 | 90 | 104.0 | 897 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| Tiled-CSL | 8 | 90 | 33.6 | 547 | 56 | 24 | 83 | 71 | 8 | 91 | 13.8 | 1.38 | 1.3e+03/3.1e+05 | selected 1.0, not_selected 0.9, math_pipe_throttle 0.7 | L1/issue pipe |
| cuBLAS | 16 | 90 | 104.7 | 893 | 91 | 38 | 16 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| Tiled-CSL | 16 | 90 | 36.5 | 513 | 52 | 26 | 81 | 60 | 15 | 92 | 13.8 | 1.14 | 3.5e+03/3.2e+05 | selected 1.0, math_pipe_throttle 1.0, not_selected 0.9 | L1/issue pipe |
| cuBLAS | 32 | 90 | 110.7 | 848 | 86 | 36 | 19 | 7 | 9 | 97 | 11.3 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 28.9, barrier 10.5, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 90 | 4.1 | 389 | 40 | 17 | 10 | 12 | 0 | 64 | 23.1 | 0.24 | 0.0e+00/0.0e+00 | long_scoreboard 35.8, imc_miss 6.1, wait 2.9 | latency (low occupancy) |
| Tiled-CSL | 32 | 90 | 40.8 | 474 | 48 | 37 | 80 | 56 | 27 | 91 | 14.4 | 0.94 | 1.6e+04/3.3e+05 | math_pipe_throttle 1.3, selected 1.0, wait 1.0 | L1/issue pipe |
| cuBLAS | 1 | 90 | 103.6 | 898 | 91 | 47 | 20 | 11 | 0 | 97 | 11.0 | 0.13 | 1.0e+00/3.4e+02 | long_scoreboard 14.6, lg_throttle 6.8, wait 1.3 | DRAM |
| Tiled-CSL+reorder | 1 | 90 | 33.1 | 553 | 56 | 24 | 83 | 71 | 8 | 92 | 13.8 | 1.38 | 1.4e+02/1.1e+05 | selected 1.0, not_selected 0.9, math_pipe_throttle 0.7 | L1/issue pipe |
| cuBLAS | 8 | 90 | 104.6 | 891 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| Tiled-CSL+reorder | 8 | 90 | 33.2 | 555 | 57 | 25 | 83 | 71 | 8 | 92 | 13.9 | 1.38 | 1.2e+03/1.0e+05 | selected 1.0, not_selected 0.9, math_pipe_throttle 0.7 | L1/issue pipe |
| cuBLAS | 16 | 90 | 104.8 | 893 | 91 | 38 | 16 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| Tiled-CSL+reorder | 16 | 90 | 36.6 | 512 | 52 | 26 | 81 | 60 | 15 | 91 | 13.8 | 1.14 | 3.1e+03/1.1e+05 | selected 1.0, math_pipe_throttle 1.0, not_selected 0.9 | L1/issue pipe |
| cuBLAS | 32 | 90 | 110.4 | 850 | 86 | 36 | 19 | 7 | 9 | 97 | 11.3 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 29.0, barrier 10.5, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 90 | 4.0 | 392 | 40 | 17 | 10 | 13 | 0 | 66 | 22.0 | 0.24 | 0.0e+00/0.0e+00 | long_scoreboard 34.1, imc_miss 7.5, wait 2.9 | latency (low occupancy) |
| Tiled-CSL+reorder | 32 | 90 | 40.9 | 473 | 48 | 37 | 81 | 56 | 27 | 91 | 14.4 | 0.95 | 1.6e+04/1.3e+05 | math_pipe_throttle 1.3, selected 1.0, wait 1.0 | L1/issue pipe |
| cuBLAS | 1 | 90 | 103.3 | 902 | 92 | 47 | 20 | 11 | 0 | 97 | 10.9 | 0.13 | 1.0e+00/3.5e+02 | long_scoreboard 14.8, lg_throttle 6.7, wait 1.3 | DRAM |
| bitmap | 1 | 90 | 53.1 | 282 | 29 | 13 | 38 | 30 | 5 | 96 | 7.8 | 0.34 | 1.0e+05/3.8e+03 | long_scoreboard 2.1, wait 1.3, selected 1.0 | latency (low occupancy) |
| cuBLAS | 8 | 90 | 104.1 | 896 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 8.9, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| bitmap | 8 | 90 | 52.8 | 286 | 29 | 13 | 39 | 30 | 5 | 95 | 7.9 | 0.33 | 1.0e+05/4.4e+03 | long_scoreboard 2.1, wait 1.3, selected 1.0 | latency (low occupancy) |
| cuBLAS | 16 | 90 | 104.4 | 895 | 91 | 38 | 16 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| bitmap | 16 | 90 | 55.3 | 279 | 28 | 18 | 39 | 28 | 9 | 96 | 7.9 | 0.31 | 1.0e+05/3.1e+03 | long_scoreboard 2.1, wait 1.5, selected 1.0 | latency (low occupancy) |
| cuBLAS | 32 | 90 | 110.7 | 848 | 86 | 36 | 19 | 7 | 9 | 97 | 11.3 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 28.9, barrier 10.4, math_pipe_throttle 1.6 | DRAM |
| cuBLAS | 32 | 90 | 3.9 | 402 | 41 | 18 | 10 | 13 | 0 | 64 | 23.8 | 0.24 | 0.0e+00/0.0e+00 | long_scoreboard 35.2, imc_miss 5.4, wait 2.9 | latency (low occupancy) |
| bitmap | 32 | 90 | 60.0 | 267 | 27 | 25 | 42 | 31 | 17 | 95 | 7.8 | 0.35 | 1.0e+05/3.8e+04 | long_scoreboard 1.6, wait 1.3, selected 1.0 | latency (low occupancy) |
| cublas | 8 | 0 | 109.4 | 853 | 87 | 36 | 22 | 7 | 9 | 97 | 11.2 | 0.07 | 0.0e+00/7.2e+05 | long_scoreboard 27.8, barrier 10.5, math_pipe_throttle 1.6 | DRAM |
| cublas_linear | 8 | 0 | 2.6 | 153 | 16 | 9 | 23 | 27 | 0 | 49 | 24.9 | 0.51 | 0.0e+00/0.0e+00 | long_scoreboard 15.0, imc_miss 3.1, wait 3.0 | idle SMs |
| cublas_linear | 8 | 0 | 104.2 | 896 | 91 | 38 | 14 | 8 | 5 | 97 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| cusparselt | 8 | 2:4 | 124.8 | 408 | 42 | 18 | 25 | 9 | 32 | 25 | 4.0 | 0.09 | 8.2e+03/0.0e+00 | math_pipe_throttle 5.2, long_scoreboard 3.7, wait 1.0 | idle SMs |
| cusparselt_best | 8 | 2:4 | 87.3 | 583 | 59 | 26 | 34 | 13 | 46 | 24 | 4.0 | 0.13 | 8.2e+03/0.0e+00 | math_pipe_throttle 5.3, wait 1.1, selected 1.0 | idle SMs |
| cutlass | 8 | 2:4 | 166.5 | 306 | 31 | 14 | 21 | 10 | 48 | 25 | 4.0 | 0.10 | 0.0e+00/0.0e+00 | math_pipe_throttle 7.0, wait 1.6, selected 1.0 | idle SMs |
| cublas | 16 | 0 | 109.3 | 855 | 87 | 37 | 22 | 7 | 9 | 97 | 11.2 | 0.07 | 0.0e+00/7.2e+05 | long_scoreboard 28.3, barrier 10.4, math_pipe_throttle 1.6 | DRAM |
| cublas_linear | 16 | 0 | 3.2 | 251 | 26 | 11 | 18 | 21 | 0 | 52 | 22.8 | 0.38 | 0.0e+00/0.0e+00 | long_scoreboard 19.0, imc_miss 3.0, wait 2.9 | latency |
| cublas_linear | 16 | 0 | 104.2 | 898 | 91 | 38 | 15 | 8 | 5 | 98 | 1.9 | 0.08 | 2.0e+03/0.0e+00 | long_scoreboard 9.0, math_pipe_throttle 1.7, selected 1.0 | DRAM |
| cusparselt | 16 | 2:4 | 127.6 | 401 | 41 | 18 | 24 | 8 | 32 | 24 | 4.0 | 0.08 | 8.2e+03/0.0e+00 | math_pipe_throttle 5.2, long_scoreboard 3.9, wait 1.0 | idle SMs |
| cusparselt_best | 16 | 2:4 | 211.8 | 241 | 25 | 11 | 22 | 7 | 37 | 25 | 4.0 | 0.07 | 1.6e+04/0.0e+00 | math_pipe_throttle 7.4, long_scoreboard 3.0, wait 1.7 | idle SMs |
| cutlass | 16 | 2:4 | 166.4 | 307 | 31 | 14 | 21 | 10 | 48 | 25 | 4.0 | 0.10 | 0.0e+00/0.0e+00 | math_pipe_throttle 7.0, wait 1.6, selected 1.0 | idle SMs |
| cublas | 32 | 0 | 107.6 | 872 | 89 | 37 | 27 | 5 | 9 | 98 | 18.7 | 0.05 | 0.0e+00/1.4e+06 | long_scoreboard 72.4, barrier 20.7, math_pipe_throttle 2.2 | DRAM |
| cublas_linear | 32 | 0 | 3.9 | 335 | 35 | 15 | 15 | 19 | 0 | 59 | 25.9 | 0.38 | 0.0e+00/0.0e+00 | long_scoreboard 25.2, wait 3.1, imc_miss 2.3 | latency |
| cublas_linear | 32 | 0 | 111.8 | 840 | 85 | 36 | 19 | 7 | 9 | 97 | 11.2 | 0.07 | 0.0e+00/0.0e+00 | long_scoreboard 29.6, barrier 10.0, math_pipe_throttle 1.6 | DRAM |
| cublas_linear | 32 | 0 | 3.9 | 405 | 42 | 18 | 12 | 14 | 0 | 64 | 22.9 | 0.25 | 0.0e+00/0.0e+00 | long_scoreboard 35.5, imc_miss 3.1, wait 2.9 | latency (low occupancy) |
| cusparselt | 32 | 2:4 | 134.9 | 382 | 39 | 17 | 24 | 8 | 30 | 25 | 3.9 | 0.08 | 8.2e+03/0.0e+00 | math_pipe_throttle 5.2, long_scoreboard 4.7, wait 1.0 | idle SMs |
| cusparselt_best | 32 | 2:4 | 86.9 | 592 | 60 | 26 | 38 | 13 | 46 | 24 | 4.0 | 0.13 | 8.2e+03/0.0e+00 | math_pipe_throttle 5.3, wait 1.1, selected 1.0 | idle SMs |
| cutlass | 32 | 2:4 | 166.4 | 310 | 31 | 14 | 21 | 10 | 48 | 25 | 4.0 | 0.10 | 0.0e+00/0.0e+00 | math_pipe_throttle 7.0, wait 1.6, selected 1.0 | idle SMs |
