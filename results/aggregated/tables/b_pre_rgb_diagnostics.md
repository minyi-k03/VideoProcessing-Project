# B 계열 RGB 복원 전후 PSNR(Y) 진단 표

| patch_pool_id | dataset | config_id | n_seeds | mean_psnr_y | mean_psnr_y_pre_rgb | diff_pre_minus_post | run_ids |
| --- | --- | --- | --- | --- | --- | --- | --- |
| div2k_x4_p96_n10000_s42_e8bc539e | BSD100 | AB | 3 | 26.6494 | 26.6492 | -0.0002 | d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s0,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s1,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s2 |
| div2k_x4_p96_n10000_s42_e8bc539e | BSD100 | B | 3 | 26.6741 | 26.6744 | 0.0003 | d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s0,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s1,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s2 |
| div2k_x4_p96_n10000_s42_e8bc539e | Set14 | AB | 3 | 27.1802 | 27.1798 | -0.0004 | d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s0,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s1,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s2 |
| div2k_x4_p96_n10000_s42_e8bc539e | Set14 | B | 3 | 27.2129 | 27.2125 | -0.0003 | d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s0,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s1,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s2 |
| div2k_x4_p96_n10000_s42_e8bc539e | Set5 | AB | 3 | 29.9697 | 29.9668 | -0.0029 | d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s0,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s1,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s2 |
| div2k_x4_p96_n10000_s42_e8bc539e | Set5 | B | 3 | 30.0401 | 30.0370 | -0.0031 | d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s0,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s1,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s2 |
| div2k_x4_p96_n10000_s42_e8bc539e | Urban100 | AB | 3 | 24.0687 | 24.0668 | -0.0019 | d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s0,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s1,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-AB-s2 |
| div2k_x4_p96_n10000_s42_e8bc539e | Urban100 | B | 3 | 24.0882 | 24.0865 | -0.0017 | d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s0,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s1,d4c44390f82c48b0bc88ee53c792c2dbc7ea0198-B-s2 |

- 결과 표에는 공통 평가 경로(`psnr_y`) 값만 사용합니다.
