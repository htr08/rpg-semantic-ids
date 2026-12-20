# RQ4 — Đánh giá mở rộng trên Amazon Beauty

Các độ đo hệ gợi ý mô tả độ chính xác, độ phủ catalog, độ đa dạng và kết quả theo nhóm. Phân khúc người dùng dùng k-means trên hành vi train. Cùng một split test leave-last-out có 22.363 user và 12.101 item cho mọi mô hình. Xếp hạng giữ item đã xem. Không nhãn test nào là item đã xem (0/22.363), nên item đã xem trong top-10 luôn là lượt trượt. [Kết quả JSON và checksum](rq4_analysis.json) · [Định nghĩa các độ đo](../docs/evaluation.md)

**Kết luận.** RPG có NDCG@10 cao nhất toàn tập (Hybrid 0,04548, OPQ 0,04194), trên AR-Rec (0,03097) và ItemKNN chọn trên validation (0,02971). Mọi mô hình trừ ItemKNN cấu hình mặc định dồn phần lớn top-10 vào nhóm head: 87,67% với AR-Rec, 83,70% với OPQ, 79,70% với Hybrid, 73,14% với SASRec-BCE và 71,07% với ItemKNN chọn trên validation, trong khi chỉ 43,32% nhãn test thuộc head. ItemKNN mặc định (k = 100, shrink = 0) phủ 98,38% catalog và đưa 72,48% vị trí vào long-tail nhưng NDCG@10 chỉ 0,02322; chọn k và shrink trên validation tăng NDCG@10 lên 0,02971 và giảm long-tail xuống 28,93%, tức ItemKNN đổi độ phủ long-tail lấy độ chính xác. Ở nhóm item đích có 0–5 tương tác train, mọi mô hình đều thấp: ItemKNN mặc định cao nhất (0,01805), Hybrid (0,00790) và ItemKNN chọn trên validation (0,00770) gần nhau, OPQ 0,00649. Hybrid tăng NDCG@10 tương đối 8,42% so với OPQ; mức tăng có ý nghĩa theo user (p = 4,00 × 10⁻⁹) nhưng chưa đạt ngưỡng 0,05 ở mức seed (Welch p = 0,062). Coverage tăng từ 41,58% lên 54,09% ở trung bình ba seed, nhưng khoảng theo seed chồng nhau (OPQ 34,09–51,50%, Hybrid 47,63–62,66%; Welch p = 0,14); chỉ tính item chưa xem trong top-10, mức tăng còn từ 41,05% lên 51,75% (Welch p = 0,19). So với PQ, đối chứng cùng cách lượng tử hóa, Hybrid cao hơn 0,00145 NDCG@10 (p theo user = 0,0089; Welch p = 0,080): mức tăng nằm ở item đích có 0–20 lượt train (xu hướng, p Holm ≥ 0,11), còn ở item trên 20 lượt và phân khúc 3 Hybrid không hơn PQ (mục [Đối chứng của Hybrid](#đối-chứng-của-hybrid-pq-và-text24)).

## Bảng so sánh chung

Với SASRec và RPG, lấy trung bình metric của ba seed 42–44. Coverage là trung bình độ phủ của từng seed. Các cột NDCG@10, Coverage@10 và Long-tail@10 ghi độ lệch chuẩn mẫu khi có nhiều seed. AR-Rec dùng cấu hình đã chọn trên validation (max_len 2, min_support 0,0001, min_confidence 0,05). ItemKNN có hai bản: cấu hình mặc định của baseline (k = 100, shrink = 0) và cấu hình chọn trên validation từ lưới 30 cấu hình theo cùng tiêu chí với AR-Rec (k = 20, shrink = 100). Bản mặc định giữ lại làm đối chiếu. [Kết quả chọn cấu hình AR-Rec](ar_rec_sweep.md) · [Chọn cấu hình ItemKNN](arrec_vs_itemknn.md)

RPG Hybrid dùng 24 mã từ embedding văn bản Sentence-T5 và 8 mã từ embedding SVD đồng xuất hiện tính trên train. Hai phần qua PCA whitening riêng rồi được nối và lượng tử hóa bằng FAISS `IVF1,PQ32x8`. Mỗi mô hình RPG dùng một bộ semantic ID cố định cho cả ba seed train. [Thiết kế Hybrid và nguồn checkpoint](decisions.md)

Điểm RPG trong bảng được bộ chấm chung tính lại từ ranking xuất từ checkpoint, nên NDCG@10 từng seed lệch tối đa khoảng 0,00017 so với số ghi lúc train (Hybrid seed 42: 0,04574 so với 0,04591). Chênh lệch này có thể do RNG của bộ giải mã đồ thị (lấy điểm bắt đầu ngẫu nhiên) và do môi trường chạy; hai nguồn này chưa tách được. Riêng seed giải mã, đo trên `hyb_s42`, cho độ lệch chuẩn khoảng 0,00007. [Phép thử seed giải mã](../docs/evaluation.md#độ-nhạy-với-seed-giải-mã)

| Mô hình | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | Coverage@10 | Long-tail@10 | Đa dạng danh mục@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0,00720 | 0,01145 | 0,00398 | 0,00535 | 0,08% | 0,00% | 0,933 |
| ItemKNN (mặc định) | 0,02661 | 0,04440 | 0,01743 | 0,02322 | **98,38%** | **72,48%** | 0,890 |
| ItemKNN (chọn trên validation) | 0,03416 | 0,05715 | 0,02235 | 0,02971 | 94,73% | 28,93% | 0,850 |
| SASRec-BCE | 0,02975 | 0,05192 | 0,01535 | 0,02243 ± 0,00025 | (91,41 ± 1,62)% | (26,86 ± 3,37)% | 0,890 |
| AR-Rec | 0,03568 | 0,05621 | 0,02440 | 0,03097 | 23,54% | 12,33% | 0,873 |
| RPG OPQ | 0,04929 | 0,07277 | 0,03438 | 0,04194 ± 0,00184 | (41,58 ± 8,96)% | (16,30 ± 2,02)% | 0,825 |
| RPG Hybrid | **0,05405** | **0,07946** | **0,03727** | **0,04548 ± 0,00084** | (54,09 ± 7,74)% | (20,30 ± 2,42)% | 0,808 |

So với OPQ, Hybrid tăng NDCG@10 tương đối **8,42% (+0,00353)**, phủ thêm **12,51 điểm phần trăm** catalog và tăng **4,00 điểm phần trăm** long-tail. Đa dạng danh mục trong mỗi danh sách giảm từ 0,825 xuống 0,808. Popularity luôn đề xuất cùng 10 item nên có thể có đa dạng nội danh sách cao dù coverage thấp.

### Độ phủ khi bỏ item đã xem

Coverage@10 và Long-tail@10 trong bảng chung đếm cả item đã xem. Bảng dưới chỉ tính các vị trí top-10 là item chưa xem, không bù item mới vào chỗ trống; Long-tail@10 lấy trung bình theo user có ít nhất một item chưa xem.

| Mô hình | Vị trí top-10 là item đã xem | User có item đã xem trong top-10 | Coverage@10 (chưa xem) | Long-tail@10 (chưa xem) |
|---|---:|---:|---:|---:|
| Popularity | 1,42% | 2.650 | 0,08% | 0,00% |
| ItemKNN (mặc định) | 28,55% | 16.225 | **89,12%** | **73,41%** |
| ItemKNN (chọn trên validation) | 17,42% | 13.177 | 78,12% | 24,39% |
| SASRec-BCE | 12,98% | 22.073–22.176 | (79,20 ± 3,94)% | (24,58 ± 3,76)% |
| AR-Rec | 8,63% | 7.967 | 23,49% | 12,36% |
| RPG OPQ | 5,20% | 7.455–7.644 | (41,05 ± 8,88)% | (16,68 ± 2,04)% |
| RPG Hybrid | 7,05% | 9.317–9.714 | (51,75 ± 7,75)% | (20,65 ± 2,42)% |

ItemKNN và SASRec-BCE có nhiều vị trí là item đã xem nhất, nên coverage giảm nhiều nhất: bản ItemKNN chọn trên validation giảm từ 94,73% xuống 78,12% và xếp sau SASRec-BCE (79,20%) cả về coverage lẫn long-tail. RPG chỉ có 5–7% vị trí là item đã xem nên coverage gần như không đổi (OPQ 41,58% → 41,05%, Hybrid 54,09% → 51,75%). Mức tăng coverage của Hybrid so với OPQ còn 10,70 điểm phần trăm (Welch p = 0,19). Thứ tự các mô hình còn lại không đổi.

Nhóm head gồm khoảng 20% catalog phổ biến nhất theo train, chiếm **60,39% tương tác train** và **43,32% nhãn test**. Mốc long-tail tương ứng là **39,61%** và **56,68%**. So với hai mốc này, mọi mô hình trừ ItemKNN mặc định dồn top-10 vào head nhiều hơn: long-tail@10 của ItemKNN chọn trên validation là 28,93%, SASRec-BCE 26,86%, Hybrid 20,30%, OPQ 16,30%, AR-Rec 12,33% và Popularity 0%. ItemKNN mặc định đưa 72,48% vị trí vào long-tail và phủ 98,38% catalog.

### Kiểm định theo user

Lấy trung bình NDCG@10 qua các seed của từng mô hình cho từng user, sau đó chạy paired t-test hai phía trên 22.363 cặp. Mỗi chênh lệch là điểm mô hình trừ điểm OPQ. Bảng ghi p-value chưa hiệu chỉnh, phản ánh biến thiên giữa các user khi cố định những checkpoint và bộ ID đã dùng.

| Mô hình so với OPQ | Δ NDCG@10 | t | p-value |
|---|---:|---:|---:|
| Popularity | −0,03660 | −34,52 | 1,61 × 10⁻²⁵⁴ |
| ItemKNN (mặc định) | −0,01873 | −18,04 | 3,10 × 10⁻⁷² |
| ItemKNN (chọn trên validation) | −0,01224 | −11,72 | 1,18 × 10⁻³¹ |
| SASRec-BCE | −0,01952 | −21,94 | 1,42 × 10⁻¹⁰⁵ |
| AR-Rec | −0,01097 | −10,32 | 6,25 × 10⁻²⁵ |
| RPG PQ | +0,00209 | 3,86 | 1,14 × 10⁻⁴ |
| RPG text24 | +0,00035 | 0,62 | 0,536 |
| **RPG Hybrid** | **+0,00353** | **5,89** | **4,00 × 10⁻⁹** |

Ở mức lần train, Welch hai phía với ba seed mỗi mô hình cho p = 0,062 ở NDCG@10, 0,080 ở Recall@10, 0,143 ở Coverage@10 và 0,095 ở Long-tail@10; chỉ tính item chưa xem, p = 0,192 ở Coverage@10 và 0,097 ở Long-tail@10 (chưa hiệu chỉnh). Cả ba lượt Hybrid đều có NDCG@10 cao hơn cả ba lượt OPQ, song kiểm định ở mức seed vẫn ở trên ngưỡng 0,05 với cỡ mẫu này. Kết quả vẫn điều kiện trên một bộ ID cho mỗi mô hình. [Điểm từng seed và kiểm định](rq4_analysis.json)

## Cold-start theo tần suất item đích

Chia nhóm theo số lần item đúng xuất hiện trong train. Năm nhóm dưới đây phủ đủ 22.363 user; nhóm cuối gồm 7.838 user (35,05%) có item đích xuất hiện hơn 20 lần trong train.

| Tần suất train | User | Popularity | ItemKNN (mặc định) | ItemKNN (chọn trên validation) | SASRec-BCE | AR-Rec | RPG OPQ | RPG Hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–5 | 6.197 | 0,00000 | **0,01805** | 0,00770 | 0,00601 | 0,00647 | 0,00649 | 0,00790 |
| 6–10 | 4.261 | 0,00000 | 0,01980 | 0,01659 | 0,01052 | **0,02036** | 0,01299 | 0,01692 |
| 11–15 | 2.538 | 0,00000 | 0,01796 | 0,02050 | 0,01316 | 0,03433 | 0,03440 | **0,03904** |
| 16–20 | 1.529 | 0,00000 | 0,01519 | 0,02314 | 0,01387 | **0,03233** | 0,02894 | 0,03141 |
| > 20 | 7.838 | 0,01525 | 0,03243 | 0,05850 | 0,04655 | 0,05475 | 0,09069 | **0,09553** |

NDCG@10 của Hybrid cao hơn OPQ ở cả năm nhóm (trung bình ba seed). Với nhóm 0–5, ItemKNN mặc định đạt 0,01805; Hybrid (0,00790) và ItemKNN chọn trên validation (0,00770) gần nhau. AR-Rec dẫn đầu hai nhóm 6–10 và 16–20. Ở nhóm trên 20 lượt, RPG cách xa các mô hình còn lại (Hybrid 0,09553, OPQ 0,09069, ItemKNN chọn trên validation 0,05850).

Bảng dưới ghi khoảng min–max theo seed của NDCG@10 trong từng nhóm và paired t-test theo user trên điểm trung bình seed (chưa hiệu chỉnh, cố định các checkpoint đã dùng). Ở nhóm 0–5, 16–20 và trên 20 lượt, khoảng theo seed của hai mô hình chồng nhau; nhóm 16–20 có p = 0,19.

| Tần suất train | RPG OPQ (theo seed) | RPG Hybrid (theo seed) | Δ Hybrid − OPQ | p-value |
|---|---:|---:|---:|---:|
| 0–5 | 0,00509–0,00762 | 0,00720–0,00854 | +0,00141 | 0,0070 |
| 6–10 | 0,01257–0,01372 | 0,01633–0,01750 | +0,00394 | 7,76 × 10⁻⁵ |
| 11–15 | 0,03239–0,03722 | 0,03814–0,04053 | +0,00464 | 0,0018 |
| 16–20 | 0,02629–0,03049 | 0,02898–0,03496 | +0,00247 | 0,19 |
| > 20 | 0,08719–0,09408 | 0,09087–0,09867 | +0,00484 | 8,51 × 10⁻⁴ |

## Phân khúc người dùng

K-means tạo ba nhóm với seed 42 và 20 lần khởi tạo. Ba đặc trưng chỉ dùng train gồm log(1 + độ dài lịch sử), đa dạng danh mục theo khoảng cách Jaccard và tỉ lệ tương tác với item thuộc 20% catalog phổ biến nhất. Chuẩn hóa ba đặc trưng trước khi phân cụm. Không có user nào thiếu giá trị đa dạng. Số nhóm do phân tích chọn để trình bày hồ sơ, còn NDCG trên test chỉ dùng sau khi đã có nhóm.

| Nhóm | User | Lịch sử trung bình | Đa dạng danh mục train | Tỉ lệ item phổ biến |
|---|---:|---:|---:|---:|
| 1 — ngắn, ít đa dạng | 2.906 | 4,13 | 0,542 | 54,72% |
| 2 — ngắn, đa dạng | 14.671 | 4,35 | 0,969 | 52,67% |
| 3 — dài, thiên về item phổ biến | 4.786 | 16,29 | 0,933 | 68,25% |

| Nhóm | Popularity | ItemKNN (mặc định) | ItemKNN (chọn trên validation) | SASRec-BCE | AR-Rec | RPG OPQ | RPG Hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,00760 | 0,04101 | 0,04999 | 0,03213 | 0,04027 | 0,05372 | **0,06079** |
| 2 | 0,00577 | 0,02303 | 0,02968 | 0,01883 | 0,03012 | 0,03185 | **0,03565** |
| 3 | 0,00269 | 0,01299 | 0,01747 | 0,02756 | 0,02793 | 0,06573 | **0,06629** |

Hybrid tăng NDCG@10 nhiều nhất ở nhóm 1 (+0,00707, p = 4,35 × 10⁻⁴). Nhóm 2 chiếm **65,60%** số user và có NDCG@10 thấp nhất trong ba nhóm với cả OPQ và hybrid (+0,00380, p = 3,58 × 10⁻⁸). Ở nhóm 3, mức tăng từ OPQ sang hybrid chỉ khoảng 0,00056 (p = 0,68) và khoảng theo seed của hai mô hình chồng nhau.

| Nhóm | RPG OPQ (theo seed) | RPG Hybrid (theo seed) |
|---|---:|---:|
| 1 | 0,05267–0,05529 | 0,06034–0,06120 |
| 2 | 0,02985–0,03311 | 0,03491–0,03607 |
| 3 | 0,06276–0,06874 | 0,06392–0,06816 |

![NDCG theo tần suất item đích và phân khúc user](figures/rq4_ndcg.png)

## Đối chứng của Hybrid: PQ và text24

Hybrid lấy 24 mã đầu từ PQ, nên chênh lệch Hybrid − OPQ gộp hai thay đổi: đổi cách lượng tử hóa (OPQ sang PQ) và thay 8 mã văn bản cuối bằng 8 mã hành vi. Mục này tách hai phần bằng hai đối chứng đã train trước đó: PQ (32 mã văn bản, 24 mã đầu trùng Hybrid; RQ1) và text24 (chỉ 24 mã đầu, bỏ hẳn 8 mã cuối, nên khác Hybrid cả về số mã lẫn đồ thị giải mã; PR `upgrade/hybrid-ids`). Ranking được xuất lại từ checkpoint của gói A và chấm bằng bộ chấm chung, không train thêm; NDCG@10 từng seed lệch tối đa 0,00035 so với số ghi lúc train (`experiments/log.csv`, dòng `rq4_pq_text24_rankings_s42-44`). PQ và text24 không vẽ trong hình trên.

| Mô hình | Recall@10 | NDCG@10 | Coverage@10 | Long-tail@10 | Δ NDCG@10 so với OPQ (p theo user) |
|---|---:|---:|---:|---:|---:|
| RPG OPQ | 0,07277 | 0,04194 ± 0,00184 | (41,58 ± 8,96)% | (16,30 ± 2,02)% | – |
| RPG PQ | 0,07521 | 0,04403 ± 0,00035 | (37,40 ± 5,69)% | (16,21 ± 1,43)% | +0,00209 (1,14 × 10⁻⁴) |
| RPG text24 | 0,07238 | 0,04229 ± 0,00045 | (41,61 ± 4,02)% | (18,56 ± 0,88)% | +0,00035 (0,536) |
| RPG Hybrid | **0,07946** | **0,04548 ± 0,00084** | (54,09 ± 7,74)% | (20,30 ± 2,42)% | +0,00353 (4,00 × 10⁻⁹) |

So với PQ, Hybrid cao hơn 0,00145 NDCG@10 (p theo user = 0,0089; Welch theo seed p = 0,080) và 0,00425 Recall@10 (Welch p = 0,017). Coverage@10 của PQ thấp hơn OPQ, nên mức phủ thêm của Hybrid không đến từ PQ: Hybrid − PQ là +16,69 điểm phần trăm (Welch p = 0,044). Các p-value toàn tập chưa hiệu chỉnh. text24 thấp hơn PQ ở mọi nhóm dưới đây, tức bỏ 8 mã văn bản cuối làm giảm NDCG@10; chênh lệch Hybrid − text24 (+0,00319, p theo user = 5,25 × 10⁻⁹) vì vậy gộp tác động của mã hành vi với việc có thêm 8 mã, và PQ là đối chứng chính.

**NDCG@10 theo nhóm.** Cột p là paired t-test theo user trên điểm trung bình seed; Holm hiệu chỉnh trên 8 nhóm (5 nhóm tần suất, 3 phân khúc) riêng cho cặp Hybrid − PQ. Cột cuối là khoảng min–max theo seed của Hybrid và PQ.

| Nhóm | User | RPG OPQ | RPG PQ | RPG text24 | RPG Hybrid | Δ Hybrid − PQ | p | p (Holm) | Hybrid / PQ theo seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tần suất 0–5 | 6.197 | 0,00649 | 0,00663 | 0,00606 | **0,00790** | +0,00127 | 0,016 | 0,11 | 0,00720–0,00854 / 0,00585–0,00729 |
| Tần suất 6–10 | 4.261 | 0,01299 | 0,01533 | 0,01428 | **0,01692** | +0,00160 | 0,063 | 0,25 | 0,01633–0,01750 / 0,01469–0,01598 |
| Tần suất 11–15 | 2.538 | 0,03440 | 0,03604 | 0,03450 | **0,03904** | +0,00301 | 0,045 | 0,22 | 0,03814–0,04053 / 0,03582–0,03644 |
| Tần suất 16–20 | 1.529 | 0,02894 | 0,02721 | 0,02608 | **0,03141** | +0,00421 | 0,027 | 0,16 | 0,02898–0,03496 / 0,02661–0,02790 |
| Tần suất > 20 | 7.838 | 0,09069 | 0,09507 | 0,09185 | **0,09553** | +0,00045 | 0,73 | 1 | 0,09087–0,09867 / 0,09461–0,09571 |
| Phân khúc 1 | 2.906 | 0,05372 | 0,05946 | 0,05866 | **0,06079** | +0,00133 | 0,45 | 1 | 0,06034–0,06120 / 0,05893–0,05981 |
| Phân khúc 2 | 14.671 | 0,03185 | 0,03341 | 0,03262 | **0,03565** | +0,00224 | 3,54 × 10⁻⁴ | 0,0028 | 0,03491–0,03607 / 0,03273–0,03383 |
| Phân khúc 3 | 4.786 | 0,06573 | **0,06720** | 0,06199 | 0,06629 | −0,00091 | 0,50 | 1 | 0,06392–0,06816 / 0,06437–0,07007 |

Hai thay đổi tác động lên các nhóm khác nhau. Ở item đích có trên 20 lượt train và ở phân khúc 1, gần hết mức tăng Hybrid − OPQ đã có ở PQ (PQ − OPQ: +0,00438, p = 0,0012 và +0,00574, p = 0,0013; cả hai Holm 0,0097), còn Hybrid không khác PQ (p = 0,73 và 0,45). Ở item đích có 0–20 lượt train, Hybrid cao hơn PQ ở cả bốn nhóm (+0,00127 đến +0,00421), và phần này lớn hơn mức PQ − OPQ ở nhóm 0–5 (+0,00014, p = 0,71), 11–15 (+0,00163, p = 0,25) và 16–20 (−0,00174, p = 0,25); ở nhóm 6–10, PQ − OPQ (+0,00234, p = 0,0016) lớn hơn Hybrid − PQ. Ở nhóm 6–10, 11–15 và 16–20, cả ba seed Hybrid cao hơn cả ba seed PQ; ở nhóm 0–5, hai khoảng chạm nhau. Sau hiệu chỉnh Holm, chỉ phân khúc 2 còn p < 0,05 (0,0028), nên các chênh lệch Hybrid − PQ theo nhóm tần suất là xu hướng. Ở phân khúc 3, Hybrid thấp hơn PQ 0,00091 (p = 0,50). Mọi so sánh vẫn điều kiện trên một bộ ID cho mỗi mô hình. [Số liệu từng nhóm và Holm](rq4_analysis.json)

## Bổ sung RQ3 — Hub trong top-10

Dùng đồ thị OPQ seed 42 để tính bậc vào, bỏ cạnh tự nối. Với mỗi sản phẩm, đếm số lần xuất hiện trong 223.630 vị trí top-10 test của từng mô hình. Spearman tính trên toàn catalog, gồm cả item không xuất hiện. Hai hàng dùng chung 20 hub có bậc vào cao nhất, chiếm 0,165% catalog.

| Ranking seed 42 | Spearman ρ | p-value | Lần xuất hiện của 20 hub | Tỉ lệ vị trí top-10 |
|---|---:|---:|---:|---:|
| RPG OPQ | 0,188 | 1,11 × 10⁻⁹⁶ | 964 | 0,431% |
| SASRec-BCE | 0,017 | 0,0644 | 465 | 0,208% |

Với OPQ seed 42, tỉ lệ vị trí của 20 hub gấp 2,61 lần phần của chúng trong catalog. Hai hub xuất hiện nhiều nhất, item 5859 (5 lượt train) và 3028, chiếm **481/964 lượt (49,9%)**. Chỉ **9/20** hub vượt mốc phân bổ đều **18,48 lượt mỗi item**. Với SASRec, tỉ lệ vị trí hub gấp 1,26 lần phần của chúng trong catalog. Hai hub xuất hiện nhiều nhất của SASRec (3395 và 11863) chiếm **288/465 lượt (61,9%)**. Kết quả là đối chiếu quan sát trên một seed.

![Tương quan giữa bậc vào và số lần xuất hiện trong top-10](figures/rpg_hub_exposure.png)

## Tái lập

Đặt ranking và kết quả của bộ chấm chung theo cấu hình phân tích. Với RPG, xuất sáu lượt checkpoint về `experiments/rpg_ranking_export/{main_s42,main_s43,main_s44,hyb_s42,hyb_s43,hyb_s44}/test` bằng `scripts.run_rpg` với cờ `--checkpoint` và `--rankings-output`. Dùng `--sent_emb_model=x/hyb` cho các lượt lai. Hai đối chứng xuất thêm `pq_s42–44` với `--sent_emb_model=x/pq` và `text24_s42–44` với `--sent_emb_model=x/text24 --n_codebook=24`, dùng đúng checkpoint ghi trong `results/<run>.json` của gói A (thư mục `pq_s4x` có nhiều checkpoint; bản dùng là bản ngày 26/11). Chấm từng ranking bằng `src.evaluate --split test --ks 5 10` để tạo `metrics.json` và `per_user.csv`. [Cấu hình phân tích](../configs/rq4_analysis.yaml) · [Hướng dẫn xuất ranking](../docs/evaluation.md#xuất-ranking-test-từ-checkpoint-rpg)

Tệp `adjacency.npy` lấy từ lượt dựng đồ thị OPQ seed 42 ở RQ3. SHA-256 của tệp được ghi trong báo cáo JSON để truy nguồn. Adjacency dựng lại ở môi trường khác (phiên bản PyTorch, CPU/GPU) có thể khác vài láng giềng, nên kiểm tra đầu vào so tổng bậc vào (2.408.099) và 20 hub kèm bậc vào với cấu hình. Khi hai đại lượng này khớp, số lần xuất hiện của 20 hub không đổi; Spearman tính trên toàn catalog có thể lệch nhẹ. Dùng `--artifacts-root` khi file ranking và adjacency nằm ngoài checkout đang chạy. Với AR-Rec và ItemKNN chọn trên validation, chạy cấu hình đã chọn và chấm như sau. `scripts.export_itemknn_rankings` dựng lại cấu hình trong `reports/arrec_vs_itemknn.json` và chỉ ghi ranking khi Recall/NDCG khớp số đã báo cáo; ItemKNN dùng phép tính float32 nên cần đúng phiên bản NumPy/SciPy trong `requirements.txt` (môi trường khác lệch khoảng 10⁻⁴). [Dựng adjacency tham chiếu](graph_hubness.md)

```bash
python -m src.ar_rec --split test --min-support 0.0001 --min-confidence 0.05 --max-len 2 \
  --ks 5 10 --output-dir experiments/rq4/ar_rec/test
python -m src.evaluate --rankings experiments/rq4/ar_rec/test/rankings.jsonl --model-name ar_rec \
  --split test --ks 5 10 --output-dir experiments/rq4/ar_rec/test
python -m scripts.export_itemknn_rankings
python -m src.evaluate --rankings experiments/rq4/itemknn_val_selected/test/rankings.jsonl \
  --model-name itemknn_val_selected --split test --ks 5 10 --output-dir experiments/rq4/itemknn_val_selected/test
python -m scripts.analyze_rq4 --output reports/rq4_analysis.json --figures-dir reports/figures
```
