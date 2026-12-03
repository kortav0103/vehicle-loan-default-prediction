# Cẩm Nang Đọc Hiểu Biểu Đồ, Kịch Bản Thuyết Trình & Q&A Phản Biện (Bản 18 Slide)
**Đề tài:** Vehicle Loan Default Prediction — An Empirical Machine Learning Study  
**Môn học:** CO3135 — Programming for Artificial Intelligence and Data Science (HCMUT CSE)  
**Người trình bày:** Dương Đăng Khoa (`2352551` — Nhóm 9, Lớp CC01) | **GVHD:** Thầy Trần Huy  
**Slide tương ứng:** `Group9_CC01_Slides.pdf` (**18 trang**, thời lượng mục tiêu **13.5 – 15 phút**)

> **Cách dùng nhanh tài liệu này trước giờ lên thuyết trình:**
> 1. **Phần A (2 phút):** Quét qua từ điển tiếng Việt đời thường để không bao giờ bị khớp khi nhắc thuật ngữ tiếng Anh trên slide.
> 2. **Phần B (5 phút):** Vừa mở `Group9_CC01_Slides.pdf` vừa xem giải mã đúng **9 hình/sơ đồ** xuất hiện trên 18 slide (`Slide 6, 8, 10, 11, 12, 13, 14, 15, 16`).
> 3. **Phần C (14 phút):** Kịch bản nói theo cấu trúc **4 Hồi kể chuyện** bám sát từng trang từ **Slide 1 → Slide 18**, kèm câu chuyển slide mượt và mốc thời gian chuẩn.
> 4. **Phần D (5 phút):** **12 câu hỏi phản biện thầy hay hỏi xoáy nhất** (kèm các bẫy ngay trên hình của slide) và cách trả lời gọn, chắc nịch.

---

## PHẦN A: TỪ ĐIỂN HIỂU NHANH BẰNG TIẾNG VIỆT ĐỜI THƯỜNG

| Thuật ngữ trên slide | Hiểu nôm na bằng tiếng Việt |
| :--- | :--- |
| **FPD** (*First Payment Default*) | **Vỡ nợ ngay kỳ đầu tiên** — khách nhận xe xong, đến tháng đóng tiền thứ nhất đã không trả. |
| **Thin-file** (*No Credit Score*) | **Hồ sơ mỏng / chưa có điểm tín dụng** — khách lần đầu vay ngân hàng, chưa từng có lịch sử tín dụng (nhóm mã `<300` chiếm **55.66%** toàn bộ dữ liệu). |
| **LTV** (*Loan-to-Value*) | **Tỷ lệ vay trên giá trị xe**. Ví dụ xe 100 triệu, khách vay 85 triệu (chỉ trả trước 15 triệu) → LTV = 85%. LTV càng cao, khách càng ít "xót của" nên càng dễ bỏ xe. |
| **LGD** (*Loss Given Default*) | **Tỷ lệ mất vốn khi vỡ nợ** = **50%** tiền gốc (thu hồi xe cũ bán lại chỉ gỡ được một nửa), so với **10%** biên lợi nhuận trên khoản vay tốt → tỷ lệ thiệt hại **5 : 1**. |
| **Data Leakage** (Rò rỉ dữ liệu) | **Mô hình "nhìn trộm đề thi"** — thông tin tương lai hoặc đáp án lọt vào quá trình xử lý/huấn luyện, làm điểm số cao giả tạo. |
| **OOT** (*Out-of-Time*) | **Kiểm tra trên tương lai**: học bằng hợp đồng cũ (`01/08 – 22/10`), khóa kín hợp đồng mới (`23/10 – 31/10`) để thi 1 lần duy nhất. Đối lập với **Random 80/20** (trộn lẫn mọi ngày). |
| **OOF TE** (*Out-of-Fold Target Encoding*) | **Đổi mã đại lý / chi nhánh / mã vùng thành tỷ lệ vỡ nợ lịch sử có làm mịn ($m=50$)**. Chữ **OOF** nghĩa là tính tỷ lệ đó từ các fold *khác* rồi mới gán vào, để dòng $i$ không bao giờ tự nhìn đáp án của chính nó. |
| **Ablation** | **Thử nghiệm cộng dồn từng tầng đặc trưng** (`F0 → F1 → F2_safe`) để đo chính xác nhóm biến nào thực sự mang lại giá trị. |
| **ROC-AUC & PR Lift** | **ROC-AUC** đo khả năng xếp hạng rủi ro (`0.6621` = 66.2% xác suất chấm điểm người vỡ nợ cao hơn người trả tốt). **PR Lift (`1.53×`)** = PR-AUC (`0.3910`) cao gấp `1.53` lần mức đoán ngẫu nhiên (`0.2559`). |
| **ECE** (*Expected Calibration Error*) | **Sai số độ thật thà của xác suất** (càng gần 0 càng tốt). Nếu model báo "20% rủi ro" và thực tế đúng 20% vỡ nợ → `ECE ≈ 0`. Nếu thực tế tới 25% vỡ nợ → `ECE ≈ 0.05`. |
| **SMOTE** | Tạo **khách hàng giả** cho nhóm vỡ nợ bằng cách nội suy giữa 2 khách hàng gần nhau. Trên dữ liệu bảng nhiều biến 0/1, SMOTE sinh ra giá trị thập phân phi thực tế làm hỏng cây quyết định. |
| **Bayes Cutoff ($\tau$)** | **Ngưỡng quyết định theo chi phí**. Vì mất vốn đau gấp 5 lần mất lãi (`5:1`), công thức Bayes cho ngưỡng tối ưu $\tau = \frac{1}{1+5} = \mathbf{0.167}$ (nguy cơ từ 16.7% trở lên là phải lưu ý ngay, thay vì đợi tới 50%). |
| **TreeSHAP** | Công cụ **"chụp X-quang" mô hình cây**, bóc tách chính xác từng yếu tố (LTV, đại lý, điểm tín dụng...) kéo rủi ro tăng thêm hay giảm đi bao nhiêu. |

---

## PHẦN B: GIẢI MÃ ĐÚNG 9 HÌNH & SƠ ĐỒ TRÊN 18 SLIDE

Vừa mở `Group9_CC01_Slides.pdf` vừa xem mục tương ứng bên dưới để nắm chắc từng cột, trục và mũi tên:

1. **Slide 6 — `simple_01_data_patterns.png` (*Two Key Patterns in the Data*):**
   * **Panel A (Trái — Trượt rủi ro theo thời gian):** 4 cột so sánh tỷ lệ vỡ nợ: `Aug 2018` (`21.6%`), `Sep 2018` (`19.2%`), trung bình toàn tập học `Dev Mean (Aug–Oct 22)` (`20.6%`), và cột đỏ `Locked Test (Oct 23–31)` vọt lên **`25.6%`** (**`+5.0 pp jump`**) do làn sóng giải ngân mùa lễ hội cuối tháng 10 (đỉnh 31/10 lên `29.7%`).
   * **Panel B (Phải — Hai chế độ điểm tín dụng):** So sánh 4 mốc trên tập Dev: an toàn nhất `Grade B` (**`12.0%`**), trung bình Dev (**`20.6%`**), nhóm chưa có lịch sử tín dụng `Code 0` chiếm ~50% dữ liệu (**`22.2%`** — cao hơn trung bình), và nhóm điểm xấu nhất `Grade M` (**`29.5%`**).
   * *Lưu ý phát ngôn chuẩn:* Nhấn rõ `22.2%` là của nhóm **Code 0 (`49.8%` tập Dev)**, còn toàn bộ nhóm `<300` (gồm cả các mã 11–18) là **`55.66%`** — tránh gộp hai số thành một câu dễ bị vặn.

2. **Slide 8 — `simple_02_pipeline.png` (*Our Leakage-Free Pipeline*):**
   * **Hàng trên (5 khối nối tiếp):** `1. Clean` (bỏ `UniqueID`, sửa năm sinh) → `2. Split` (cắt ngày `23/10`) → `3. Features` (tỷ lệ tài chính + rủi ro kênh) → `4. Train` (6 model, 5-fold CV) → `5. Decide` (ngưỡng chi phí + TreeSHAP).
   * **Thanh dưới (Dòng thời gian OOT):** Khối xanh dài = **Development Set (`Aug 1 – Oct 22`, `182,501` hồ sơ, `20.6%` FPD)**; Khối đỏ bên phải = **Locked Test (`Oct 23–31`, `50,653` hồ sơ, `25.6%` FPD)** — **0 ngày trùng nhau**, mọi scaler/encoder/ngưỡng đều đóng băng trên Dev.

3. **Slide 10 — `simple_03_model_benchmark.png` (*Result 1: Boosted Trees Lead*):**
   * Biểu đồ thanh ngang xếp hạng 6 mô hình theo **Locked OOT ROC-AUC ($N = 50{,}653$)** kèm PR Lift:
     * **#1 `LightGBM (Tuned)` (`0.6621`, `1.53×` PR lift — Champion)** & **#2 `XGBoost (Tuned)` (`0.6620`, `1.53×`)** dẫn đầu rõ rệt.
     * **#3 `Random Forest` (`0.6554`, `1.49×`)**, **#4 `Logistic Regression` (`0.6525`, `1.47×`)**, **#5 `MLP` (`0.6525`, `1.47×` — nhưng train chậm hơn `4.4×` so với LR)**, **#6 `Decision Tree` (`0.6270`, `1.37×`)**.

4. **Slide 11 — `simple_04_feature_ablation.png` (*Result 2: Channel Risk Drives the Biggest Gain*):**
   * 3 cột tăng bậc OOT ROC-AUC của `LightGBM`:
     * `F0: Clean Raw (84 features)` = **`0.6483`**
     * `F1: + Domain Ratios (117 features)` = **`0.6506`** (**`+0.0023`** từ tách điểm `<300` & 29 biến tỷ lệ/cờ bất thường)
     * `F2_safe: + Channel Risk (123 features — Prod)` = **`0.6621`** (**`+0.0115` bước nhảy lớn nhất!**; trên Logistic Regression bước nhảy này còn lớn hơn: **`+0.0180`**).

5. **Slide 12 — `simple_05_random_vs_oot.png` (*Result 3: Why Random Splitting Lies*):**
   * **Panel A (Trái):** Cột đôi Xanh sáng (`Random 80/20`) vs Xanh đậm (`Locked OOT`) trên 4 mô hình. Cột Random luôn cao ảo hơn từ **`+0.0091` đến `+0.0106` AUC** vì dữ liệu cùng ngày/đợt khuyến mãi bị trộn lẫn giữa train và test.
   * **Panel B (Phải):** So sánh sai số hiệu chuẩn **ECE** của `LightGBM`: trên Random chỉ **`0.0016`** (cột xanh lá tí xíu — tưởng như hoàn hảo), nhưng sang OOT thực tế vọt lên **`0.0491`** (cột đỏ cao vút — **tệ gấp `30×`** do cú sốc tăng vỡ nợ cuối tháng 10).

6. **Slide 13 — `simple_06_smote_trap.png` (*Result 4: Why SMOTE Fails on Tabular Trees*):**
   * 6 cột OOT ROC-AUC của `LightGBM` theo từng chiến lược xử lý mất cân bằng:
     * `Natural Prior` (`0.6621`, **Best Brier `0.1810`**), `Mild Weight (2.0×)` (`0.6623`), `Balanced Weight` (`0.6620`, nhưng **phá hỏng ECE lên `0.2111`!**), `Random Undersample` (`0.6613`).
     * `SMOTE (0.5)` rơi xuống **`0.6446`**, và `SMOTE (1.0)` rơi thảm xuống **`0.6252`** (**`−0.0369`** — tệ hơn cả `DecisionTree`!).
   * *Lưu ý bẫy thầy hay hỏi:* Cột `Mild Weight (2.0×)` là `0.6623`, nhỉnh hơn `Natural Prior` `0.0002` — xem ngay Câu hỏi #6 ở Phần D để trả lời cực sắc!

7. **Slide 14 — `simple_07_threshold_impact.png` (*Result 5: Cutting Financial Loss Nearly in Half*):**
   * **Panel A (Trái — Tỷ lệ bắt trúng nợ xấu Recall):** Từ ngưỡng mặc định `0.50` chỉ bắt **`1.4%`** → `Top-20%` (`0.29`): **`33.1%`** → `Bayes 3:1` (`0.25`): **`47.4%`** → **`Bayes 5:1` (`0.17`): `75.6%`** (**tăng `54×`**!).
   * **Panel B (Phải — Tổn thất vốn danh mục theo số tiền vay):** Giảm mạnh từ **`13.12%`** (ngưỡng `0.50`) → `9.95%` → `8.78%` → xuống còn **`7.13%`** ở ngưỡng `Bayes 5:1` (**giảm `45.7%` tiền mất — gần một nửa!**).

8. **Slide 15 — `simple_08_shap_drivers.png` (*Result 6: What Drives the Model?*):**
   * **Panel A (Trái — Tỷ trọng TreeSHAP theo 6 nhóm nghiệp vụ, ổn định $\rho = 0.973$ từ Dev sang OOT):** Đứng đầu là **Dealer & Region Proxies (`28.9%`)**, kế đến **Loan Size & LTV (`23.8%`)**, **Existing Accounts (`19.4%`)**, **Age & Employment (`12.6%`)**, **Past Delinquencies (`7.8%`)**, **Numeric Bureau Score (`7.5%`)**.
   * **Panel B (Phải — 10 bậc rủi ro Decile D1 → D10 trên OOT):** Tỷ lệ vỡ nợ thực tế tăng đều tăm tắp không hề gãy khúc từ **`9.4%` (`D1`)** lên **`47.2%` (`D10`)** — chênh lệch **`5.05×`**.

9. **Slide 16 — `fig_underwriting_policy.png` (*From Model to Action: 3-Tier Underwriting Policy*):**
   * Thanh xác suất $\hat{p} \in [0, 1]$ cắt bằng **2 ngưỡng đóng băng từ Dev**: $\tau_1 = 0.167$ (Bayes 5:1) và $\tau_2 = 0.317$ (Top-15%):
     * **Tier 1 — Xanh lá (`~41%`, $\hat{p} < 0.167$):** Duyệt tự động ngay; gắn chốt chặn kiểm tra thu nhập nếu khách thin-file có `LTV > 78%`.
     * **Tier 2 — Vàng cam (`~44%`, $0.167 \le \hat{p} < 0.317$):** Chuyển nhân viên thẩm định điện thoại/giấy tờ (*Human-in-the-Loop*) — bảo vệ khách tốt khỏi bị từ chối oan vì lỡ mua ở đại lý/vùng rủi ro cao.
     * **Tier 3 — Đỏ (`~15%`, $\hat{p} \ge 0.317$):** Đề nghị đóng trả trước cao hơn (kéo LTV xuống) hoặc từ chối, kèm mã lý do SHAP minh bạch & cập nhật lại mức nền theo mùa vụ.
   * *Lưu ý phát ngôn chuẩn:* Khi nói đến con số **`75.6%`**, diễn đạt chính xác là **"Kết hợp Tier 2 và Tier 3 (toàn bộ hồ sơ có $\hat{p} \ge 0.167$) giúp bắt được 75.6% tổng số ca vỡ nợ"** (riêng Tier 3 bắt `26.0%`, Tier 2 bắt thêm `49.6%`).

---

## PHẦN C: KỊCH BẢN THUYẾT TRÌNH TỰ NHIÊN THEO 4 HỒI (SLIDE 1 → 18)

Tổng thời gian nói mục tiêu: **~13 phút 50 giây** (dư hơn 1 phút đệm cho việc bấm chuyển slide và thở nhịp, vừa khít khung 15 phút).

---

### HỒI 1: ĐẶT VẤN ĐỀ & GÂY TÒ MÒ (Slide 1 – 4 | ~2 phút 35 giây)

#### Slide 1 — Title Slide *(25 giây | 0:00 – 0:25)*
> "Em xin chào thầy Trần Huy và các bạn. Em là Dương Đăng Khoa, sinh viên nhóm 9 lớp CC01. Hôm nay em xin trình bày bài tập lớn môn CO3135 với đề tài: **Dự đoán rủi ro vỡ nợ kỳ đầu tiên cho khoản vay mua xe (Vehicle Loan Default Prediction)** — một nghiên cứu thực nghiệm bằng Machine Learning trên hơn 233 nghìn hợp đồng vay thực tế."

#### Slide 2 — Table of Contents *(20 giây | 0:25 – 0:45)*
> "Bài trình bày dài khoảng 14 phút của em gồm 6 phần đi theo đúng một mạch câu chuyện: từ lý do bài toán quan trọng, các 'cái bẫy' phát hiện trong dữ liệu gốc, khoảng trống của các nghiên cứu trước, quy trình chống rò rỉ dữ liệu của em, 6 kết quả thực nghiệm kèm chính sách duyệt vay thực tế, và cuối cùng là kết luận."

#### Slide 3 — Why This Problem Matters *(55 giây | 0:45 – 1:40)*
> "Trong tài chính tiêu dùng tại các thị trường mới nổi, rủi ro đau đầu nhất là **vỡ nợ ngay kỳ thanh toán đầu tiên (First Payment Default)** — tức khách vừa nhận xe xong, tới tháng trả góp đầu tiên đã không đóng tiền.
>
> Nhìn vào 3 con số lớn trên màn hình: trên **`233,154`** hợp đồng vay mua xe của L&T Financial Services, có tới **`21.71%`** khách hàng — tức hơn 1 trên 5 người — vỡ nợ ngay kỳ đầu (mất cân bằng `3.61 : 1`).
>
> Bài toán này đặc biệt khó vì 3 lý do thực tế: thứ nhất, hơn một nửa người vay (**`55.66%`**) chưa từng có điểm tín dụng (**thin-file**); thứ hai, chi phí sai lầm rất bất đối xứng — bỏ sót 1 ca vỡ nợ làm mất khoảng **50% tiền gốc**, gấp **5 lần** biên lợi nhuận **10%** thu được từ một khách trả tốt; và thứ ba, rủi ro biến động mạnh theo mùa vụ. Mục tiêu của em là dự đoán rủi ro này **trước thời điểm giải ngân**."

#### Slide 4 — Four Questions We Answer *(55 giây | 1:40 – 2:35)*
> "Thay vì chỉ fit một mô hình rồi báo một con số AUC, em thiết kế toàn bộ thực nghiệm để trả lời **4 câu hỏi thực chiến** mà bất kỳ đội rủi ro tín dụng nào cũng phải đối mặt:
> 1. **Mô hình nào thắng trên hợp đồng tương lai** — cây tăng cường (LightGBM, XGBoost) có vượt được mô hình tuyến tính, Random Forest và mạng nơ-ron MLP không?
> 2. **Sức mạnh dự đoán thực sự đến từ đâu** — từ các chỉ số tài chính hay từ lịch sử rủi ro của đại lý, chi nhánh và khu vực?
> 3. **Chia tập ngẫu nhiên 80/20 'nói dối' chúng ta cỡ nào** so với kiểm tra theo thời gian (Out-of-Time)?
> 4. **Nên dùng SMOTE tạo dữ liệu giả, hay giữ nguyên tỷ lệ tự nhiên rồi tối ưu ngưỡng cắt theo chi phí?**"

---

### HỒI 2: KHÁM PHÁ "BẪY DỮ LIỆU" & THIẾT KẾ CHỐNG RÒ RỈ (Slide 5 – 9 | ~4 phút 15 giây)

#### Slide 5 — Data Audit: Fixing Issues Before Modeling *(55 giây | 2:35 – 3:30)*
> "Trước khi đụng vào bất kỳ thuật toán nào, em chạy một bộ kiểm toán tự động trên toàn bộ `233,154` dòng và 41 cột (xác nhận 0 hợp đồng trùng lặp và 100% đầu vào có sẵn trước khi giải ngân). Nhờ bước này, em bắt được **4 cái bẫy chí mạng**:
> - Thứ nhất, cột `UniqueID` tăng dần gần như tuyệt đối theo ngày giải ngân ($\rho = 0.9998$). Em xóa ngay cột này cùng cột hằng `MobileNo_Avl_Flag` để chặn rò rỉ thời gian.
> - Thứ hai, `19,866` ngày sinh (`8.5%`) bị lỗi năm 2 chữ số đọc nhầm sang thế kỷ `20xx` — em chuẩn hóa lại về thế kỷ 20, khôi phục độ tuổi hợp lệ `18–69`.
> - Thứ ba, `Employment.Type` thiếu `3.3%`, nhưng kiểm định thống kê cho thấy nhóm thiếu này có tỷ lệ vỡ nợ riêng biệt rõ rệt ($p = 3.1 \times 10^{-42}$), nên em giữ hẳn thành một nhãn `"MISSING"` chứ không xóa hay điền bừa.
> - Và thứ tư, **`55.7%`** bản ghi có giá trị điểm tín dụng `< 300` — đây không phải điểm xấu mà là mã quy ước cho hồ sơ chưa có điểm, nên bắt buộc phải tách riêng khỏi thang điểm thật `300–890`."

#### Slide 6 — Two Key Patterns in the Data *(55 giây | 3:30 – 4:25)*
> "Hai quy luật trực quan trên hình này định hình toàn bộ chiến lược thiết kế pipeline của em:
> - **Bên trái:** Tỷ lệ vỡ nợ biến động theo thời gian từ `21.6%` tháng 8 xuống `19.2%` tháng 9, trung bình tập học trước ngày 23/10 là **`20.6%`**, nhưng sang tuần cuối tháng 10 (`23–31/10`) lại nhảy vọt thêm **+5 điểm phần trăm lên `25.6%`** (đỉnh ngày 31/10 gần 30%) do cao điểm cho vay mùa lễ hội. Điều này chứng minh dữ liệu bị trượt phân phối rất mạnh theo thời gian.
> - **Bên phải:** Khi tách 2 chế độ điểm tín dụng trên tập học, nhóm đã có điểm thật phân tầng rủi ro rất mượt từ **`12.0%`** ở hạng tốt nhất `Grade B` lên **`29.5%`** ở hạng xấu nhất `Grade M`; còn nhóm chưa từng có lịch sử tín dụng (`Code 0`, chiếm gần `50%` tập học) có tỷ lệ vỡ nợ **`22.2%`** — cao hơn hẳn mức trung bình `20.6%`."

#### Slide 7 — Related Work & What Prior Studies Missed *(45 giây | 4:25 – 5:10)*
> "Đối chiếu với các nghiên cứu trước, em rút ra 3 khoảng trống trực tiếp dẫn tới thiết kế của đồ án:
> 1. Các benchmark lớn (Lessmann 2015, Grinsztajn 2022) cho thấy GBDT thường vượt mô hình tuyến tính và mạng nơ-ron trên dữ liệu bảng — em kiểm chứng lại điều này một cách công bằng trên 6 mô hình theo thời gian.
> 2. Một nghiên cứu gần đây năm 2025 trên chính bộ dữ liệu LTFS này báo cáo AUC tới **`0.89`**, nhưng lại dùng **chia ngẫu nhiên + SMOTE không cách ly fold** và không kiểm tra hiệu chuẩn — dễ tạo điểm số lạc quan ảo.
> 3. Nghiên cứu của van den Goorbergh (2022) chứng minh SMOTE làm méo xác suất rủi ro mà không cải thiện AUC. Vì vậy, đồ án của em đánh giá đầy đủ cả **xếp hạng, hiệu chuẩn xác suất và tổn thất tiền thật** hoàn toàn trên tập tương lai."

#### Slide 8 — Our Leakage-Free Pipeline *(50 giây | 5:10 – 6:00)*
> "Để giải quyết các khoảng trống đó, em xây dựng một pipeline 5 bước khép kín, cố định `seed = 42` và có bộ **17 unit test tự động (`pytest`)** kiểm chứng không rò rỉ dữ liệu: Làm sạch → Chia tập → Tạo đặc trưng → Huấn luyện 6 mô hình trên 5-fold CV → Chọn ngưỡng & Giải thích TreeSHAP.
>
> Điểm cốt lõi nằm ở thanh thời gian bên dưới: em **cắt dứt khoát tại ngày 23/10** với **0 ngày trùng lặp** — `182,501` hợp đồng quá khứ làm tập **Development**, và `50,653` hợp đồng cuối tháng 10 bị **niêm phong thành Locked Test**. Mọi scaler, target encoder, siêu tham số và ngưỡng cắt đều chỉ học trên tập quá khứ rồi mở tập tương lai thi đúng 1 lần duy nhất. Nhánh Random 80/20 chỉ chạy song song làm đối chứng cho Câu hỏi 3."

#### Slide 9 — Feature Engineering & Models Compared *(50 giây | 6:00 – 6:50)*
> "Cụ thể về đặc trưng và mô hình:
> - **Bên trái**, em thiết kế **3 tầng đặc trưng lồng nhau** để đo chính xác đóng góp từng nhóm: `F0` (84 đặc trưng gốc đã làm sạch), `F1` (+29 biến tài chính tách chế độ điểm tín dụng `<300`, tỷ lệ trả trước, LTV, nợ quá hạn và các cờ bất thường), và **`F2_safe`** bổ sung mã hóa rủi ro kênh cho **chi nhánh, đại lý bán xe và mã vùng**. Để chống rò rỉ, các biến kênh này được tính bằng **Out-of-Fold Empirical-Bayes Target Encoding ($m=50$)** hoàn toàn bên trong từng fold train; đại lý mới chưa từng gặp sẽ tự rơi an toàn về mức trung bình chung. *(Em cũng thử thêm mã nhân viên sale `Employee_code_ID` nhưng loại khỏi bản chính vì tỷ lệ nhân viên mới cao nhất).*
> - **Bên phải**, em so sánh **6 mô hình thuộc 4 trường phái**: Logistic Regression & Decision Tree, Random Forest, LightGBM & XGBoost (tối ưu 2 giai đoạn bằng Optuna TPE), và mạng nơ-ron MLP (128, 64). Mô hình tuyến tính và MLP được xử lý ngoại lai + `signed-log` + chuẩn hóa + lọc đa cộng tuyến, trong khi mô hình cây giữ nguyên thang đo gốc."

---

### HỒI 3: TRẢ LỜI 4 CÂU HỎI BẰNG 6 KẾT QUẢ THỰC NGHIỆM (Slide 10 – 15 | ~5 phút 25 giây)

#### Slide 10 — Result 1: Boosted Trees Lead on Future Loans *(50 giây | 6:50 – 7:40)*
> "Bước sang phần kết quả trên toàn bộ **`50,653` hợp đồng tương lai chưa từng thấy**. Trả lời **Câu hỏi 1 — Mô hình nào thắng?**
>
> **`LightGBM` tinh chỉnh (`0.6621` ROC-AUC, `0.3910` PR-AUC — gấp `1.53×` đoán ngẫu nhiên)** và **`XGBoost` tinh chỉnh (`0.6620`)** gần như đồng hạng nhất, vượt rõ Random Forest (`0.6554`), Logistic Regression (`0.6525`) và Decision Tree (`0.6270`).
>
> Đáng chú ý là mạng nơ-ron **`MLP` (`0.6525`)** chỉ hòa Logistic Regression nhưng mất thời gian train chậm hơn **`4.4×`**. Em chọn **`LightGBM`** làm mô hình Champion nhờ điểm OOT cao nhất, train chỉ `10.9` giây và hỗ trợ giải thích TreeSHAP chính xác."

#### Slide 11 — Result 2: Channel Risk Drives the Biggest Gain *(45 giây | 7:40 – 8:25)*
> "Trả lời **Câu hỏi 2 — Đặc trưng nào tạo ra bước nhảy lớn nhất?**
>
> Nhìn 3 cột trên đồ thị của LightGBM: bước từ `F0` (`0.6483`) lên `F1` (`0.6506`) nhờ tách điểm tín dụng và thêm 29 tỷ lệ tài chính đem lại mức tăng ổn định **`+0.0023`**.
>
> Nhưng **cú bứt phá lớn nhất nằm ở bước `F1 → F2_safe`**: bổ sung mã hóa rủi ro đại lý, chi nhánh và mã vùng an toàn giúp LightGBM nhảy vọt thêm **`+0.0115` lên `0.6621`** — và trên Logistic Regression mức tăng còn ấn tượng hơn là **`+0.0180`**. Điều này khẳng định trong cho vay mua xe, **khách mua qua đại lý nào và ở khu vực nào** là tín hiệu rủi ro cực kỳ quan trọng."

#### Slide 12 — Result 3: Why Random Splitting Lies *(60 giây | 8:25 – 9:25)*
> "Sang **Câu hỏi 3 — Chia tập ngẫu nhiên 80/20 đánh lừa chúng ta cỡ nào?** Đây là một trong những phát hiện quan trọng nhất của đồ án.
> - **Hình bên trái:** Trên cả 4 mô hình, cột chia ngẫu nhiên 80/20 (xanh sáng) luôn thổi phồng ROC-AUC lên thêm **`+0.0091` đến `+0.0106`** so với thực tế OOT (xanh đậm) — mức ảo này lớn bằng cả khoảng cách giữa mô hình mạnh nhất với mô hình cơ sở!
> - **Hình bên phải còn nguy hiểm hơn:** Khi chia ngẫu nhiên, sai số hiệu chuẩn xác suất **ECE** của LightGBM chỉ là **`0.0016`** — trông gần như hoàn hảo. Nhưng khi chạy trên tương lai OOT, ECE vọt thẳng lên **`0.0491`**, tức **tệ gấp `30` lần**, vì mô hình học trên mức nền `20.6%` nhưng thực tế cuối tháng 10 nhảy lên `25.6%`. Chia ngẫu nhiên đã che giấu hoàn toàn rủi ro trượt hiệu chuẩn này."

#### Slide 13 — Result 4: Why SMOTE Fails on Tabular Trees *(55 giây | 9:25 – 10:20)*
> "Trả lời nửa đầu **Câu hỏi 4 — Có nên dùng SMOTE hay gán trọng số lớp để xử lý mất cân bằng không?**
>
> Kết quả khi cô lập đúng trong từng fold rất bất ngờ với trực giác phổ thông:
> - **`SMOTE 0.5`** kéo OOT AUC của LightGBM tụt từ `0.6621` xuống `0.6446`, và **`SMOTE 1.0`** làm rơi thảm xuống **`0.6252`** (**mất `−0.0369`** — còn thấp hơn cả Decision Tree!). Lý do là nội suy tạo khách hàng giả giữa các cột nhị phân KYC/One-Hot sinh ra các mẫu phi thực tế làm cây quyết định chia sai nhánh.
> - Còn **`Balanced Weight`** tuy giữ nguyên AUC (`0.6620`) nhưng phá nát độ thật thà của xác suất, đẩy **ECE vọt lên `0.2111`**. Trong khi đó, giữ nguyên **`Natural Prior`** đạt Brier Score tốt nhất (`0.1810`) và giữ xác suất đáng tin cậy nhất."

#### Slide 14 — Result 5: Cutting Financial Loss Nearly in Half *(55 giây | 10:20 – 11:15)*
> "Thay vì làm méo dữ liệu bằng SMOTE, nửa sau của **Câu hỏi 4** chỉ ra giải pháp đúng về mặt tài chính: **giữ xác suất tự nhiên và hạ ngưỡng quyết định theo chi phí Bayes**.
> - Nếu giữ ngưỡng mặc định **`0.50`**, mô hình gần như 'ngủ gật': chỉ bắt được **`1.4%`** ca vỡ nợ (hình trái) và khiến ngân hàng chịu tổn thất **`13.12%`** tổng vốn cho vay (hình phải).
> - Khi chuyển sang ngưỡng **Bayes `5:1` (`0.167`)** đã đóng băng từ tập Dev, tỷ lệ phát hiện nợ xấu nhảy vọt **`54` lần lên `75.6%`**, và quan trọng nhất là **cắt giảm tổn thất vốn từ `13.12%` xuống chỉ còn `7.13%` — tức giảm `45.7%`, gần một nửa thiệt hại tài chính!**"

#### Slide 15 — Result 6: What Drives the Model? (Explainability) *(60 giây | 11:15 – 12:15)*
> "Để mở 'hộp đen' của LightGBM, em dùng **Exact TreeSHAP** và kiểm tra độ ổn định từ tập Dev sang tập tương lai OOT — thứ hạng đặc trưng giữ cực kỳ vững với tương quan **Spearman $\rho = 0.973$**.
> - **Hình bên trái** gom theo 6 nhóm nghiệp vụ cho thấy **kênh đại lý & vùng địa lý** chiếm tỷ trọng lớn nhất (**`28.9%`** — dẫn đầu là `supplier_id__oof_te` và `Current_pincode_ID__oof_te`), tiếp theo là **điều khoản vay & LTV (`23.8%`, đứng đầu là `ltv` và `disbursed_amount`)**, tài khoản hiện hữu (`19.4%`), nhân khẩu học (`12.6%`), quá khứ trễ hạn (`7.8%`) và điểm tín dụng (`7.5%`).
> - **Hình bên phải** chia 50,653 hợp đồng tương lai thành 10 nhóm rủi ro từ `D1` đến `D10`: tỷ lệ vỡ nợ thực tế tăng đơn điệu cực đẹp gấp **`5.05` lần**, từ **`9.4%`** ở nhóm an toàn nhất lên **`47.2%`** ở nhóm rủi ro cao nhất. Tuy nhiên, kiểm toán theo phân khúc cho thấy mô hình mạnh hơn ở nhóm đã có điểm tín dụng (`AUC 0.683`) so với nhóm thin-file (`0.645`), nơi biến đại lý/vùng có thể lấn át."

---

### HỒI 4: ĐƯA VÀO THỰC TẾ & CHỐT HẠ (Slide 16 – 18 | ~1 phút 35 giây)

#### Slide 16 — From Model to Action: 3-Tier Underwriting Policy *(50 giây | 12:15 – 13:05)*
> "Chính vì ngưỡng `0.167` đánh dấu tới ~59% hồ sơ là quá rộng để từ chối tự động hàng loạt — và biến đại lý/vùng đang chiếm tới `28.9%` trọng số — em chuyển mô hình thành **Chính sách duyệt vay 3 tầng có con người tham gia (Human-in-the-Loop)**:
> - **Tầng 1 — Xanh lá (`~41%` hồ sơ an toàn nhất, $\hat{p} < 0.167$):** Duyệt tự động ngay, chỉ kèm 1 chốt chặn kiểm tra nhanh thu nhập nếu khách thin-file vay sát giá xe (`LTV > 78%`).
> - **Tầng 2 — Vàng cam (`~44%` ở giữa, $0.167 \le \hat{p} < 0.317$):** Chuyển nhân viên gọi điện xác minh giấy tờ — vừa giúp **kết hợp cùng Tầng 3 bắt được `75.6%` số ca vỡ nợ**, vừa cứu những khách hàng tốt khỏi bị từ chối oan chỉ vì lỡ mua xe ở khu vực rủi ro cao.
> - **Tầng 3 — Đỏ (`~15%` rủi ro nhất, $\hat{p} \ge 0.317$):** Đề nghị đóng trả trước cao hơn để giảm LTV hoặc từ chối, kèm mã lý do SHAP minh bạch cho từng khách hàng."

#### Slide 17 — Conclusions & Next Steps *(35 giây | 13:05 – 13:40)*
> "Tóm gọn 4 kết luận chính của bài nghiên cứu:
> 1. **`LightGBM` tinh chỉnh** dẫn đầu trên tập tương lai (`0.6621` AUC, fit `10.9s`).
> 2. **Mã hóa rủi ro kênh đại lý/vùng an toàn (`F2_safe`)** mang lại bước nhảy hiệu năng lớn nhất (`+0.012` đến `+0.018`).
> 3. **Luôn phải đánh giá Out-of-Time**, vì chia ngẫu nhiên che giấu cú nhảy sai số hiệu chuẩn `30×`.
> 4. **Tối ưu ngưỡng chi phí trên xác suất tự nhiên thay vì SMOTE** — cắt gần một nửa tổn thất danh mục (`13.1% → 7.1%`).
>
> Trong tương lai để lên production, nhóm đề xuất 3 hướng: bổ sung dữ liệu thu nhập/dòng tiền cho nhóm thin-file để vượt trần `0.662`, kiểm soát độ lệch của biến đại lý/vùng định kỳ hàng tháng, và hiệu chuẩn lại xác suất nền mỗi mùa lễ hội."

#### Slide 18 — The End *(10 giây | 13:40 – 13:50)*
> "Toàn bộ mã nguồn, bộ test tự động và báo cáo chi tiết em đã công khai trên GitHub ở màn hình. Em xin cảm ơn thầy và các bạn đã lắng nghe, và em rất sẵn lòng trả lời các câu hỏi phản biện ạ!"

---

## PHẦN D: 12 CÂU HỎI PHẢN BIỆN THẦY HAY HỎI XOÁY & CÁCH TRẢ LỜI ĐẮT GIÁ

1. **"Sao AUC của em chỉ có `0.6621`, trong khi một số bài báo/Kaggle khác (như Wu 2025) ra tận `0.85–0.89`?"**
   > *"Dạ trên tập LTFS này, các bài đạt 0.85–0.89 đều vướng ít nhất một trong ba lỗi rò rỉ dữ liệu: giữ lại `UniqueID` (tương quan 0.9998 với ngày giải ngân), chia Random trộn lẫn ngày, hoặc chạy SMOTE trên toàn bộ tập trước khi chia train/test. Ngoài ra bộ dữ liệu gốc hoàn toàn không có thu nhập (Income) hay tỷ lệ nợ/thu nhập (DTI), và 55.7% khách chưa có lịch sử tín dụng. Mức OOT AUC `0.6621` tách được rủi ro gấp `5.05×` giữa D1 (`9.4%`) và D10 (`47.2%`) là kết quả sạch leakage và trung thực nhất ạ."*

2. **"Ở Slide 6, sao em đã vẽ cột `Locked Test (Oct 23–31) = 25.6%` ngay từ đầu? Vậy có phải lúc EDA em đã nhìn trộm tập Test rồi không?"**
   > *"Dạ không ạ! Cột 25.6% ở Slide 6 là thống kê tổng quan phân phối thời gian từ bước kiểm toán ban đầu (`audit_dataset.py`) để giải thích vì sao phải chọn mốc cắt OOT 23/10. Sau khi khóa ranh giới 23/10 xong, toàn bộ notebook EDA (`02_eda.ipynb`, Figure 1 và Figure 2 trong báo cáo) chỉ chạy trên đúng `182,501` dòng Development và che trắng hoàn toàn vùng sau 23/10 ạ."*

3. **"Làm sao em chứng minh chắc chắn pipeline của em 0% Data Leakage?"**
   > *"Dạ em đảm bảo bằng 3 lớp kiểm soát: (1) Mọi biến đổi có học tham số (Imputer, Winsorizer, Scaler, OOF Target Encoder) đều bọc trong `sklearn.Pipeline` và chỉ `.fit()` trên tập train của từng fold; (2) Dữ liệu thô được khóa mã băm SHA-256 (`verify_audit.py`); và (3) Em viết sẵn bộ **17 unit test tự động bằng `pytest`** kiểm chứng cụ thể: 0 trùng lặp ID giữa Dev/Test, đổi nhãn dòng $i$ không làm đổi giá trị Target Encoding của chính dòng $i$, SMOTE không chạm tập validation, và ngưỡng quyết định bị đóng băng từ Dev trước khi chấm Test ạ."*

4. **"Ở Slide 9, OOF Target Encoding với $m = 50$ hoạt động sao nếu ngoài tập Test gặp một đại lý (`supplier_id`) mới tinh chưa từng xuất hiện?"**
   > *"Dạ theo công thức Empirical-Bayes $\frac{\sum y + 50 \cdot \bar{y}}{n + 50}$, khi gặp đại lý mới ($n = 0$), công thức tự động trả về đúng tỷ lệ vỡ nợ trung bình toàn cục $\bar{y}_{\text{train}} \approx 20.6\%$, không bị lỗi `NaN` hay overfit. Thực tế trên tập OOT Test, tỷ lệ ID mới rất thấp: `branch_id` `0.0%`, `supplier_id` `0.80%`, `Current_pincode_ID` `0.85%`. Riêng `Employee_code_ID` cao nhất (`0.99%` ở OOT và `1.3%` ở tháng 11) nên em tách khỏi `F2_safe` ạ."*

5. **"Tại sao em phải tách riêng 2 nhánh tiền xử lý cho Linear/MLP và cho Tree? Cụ thể số cột khác nhau ra sao?"**
   > *"Dạ mô hình tuyến tính và MLP nhạy cảm với phân phối đuôi dài, số dư âm và đa cộng tuyến, nên em áp dụng cắt ngoại lai `[0.5%, 99.5%]`, phép biến đổi `SignedLog1p` (xử lý được cả số dư âm), chuẩn hóa `Robust/StandardScaler`, và loại bỏ các cột tương quan $\rho > 0.995$ (ví dụ `PRI.DISBURSED.AMOUNT` gần trùng `PRI.SANCTIONED.AMOUNT`) — nên ở `F2_safe` nhánh Linear/MLP có `120` cột. Còn mô hình cây chỉ so sánh thứ tự ngưỡng nên giữ nguyên thang đo gốc (`123` cột) ạ."*

6. **"Ở Slide 13, nhìn kỹ thì cột `Mild Weight (2.0×)` là `0.6623`, cao hơn `Natural Prior` (`0.6621`) một chút — sao em không chọn `Mild Weight`?"** *(Câu hỏi bẫy cực hay!)*
   > *"Dạ cảm ơn thầy đã soi rất kỹ! Chênh lệch `+0.0002` AUC là nhiễu rất nhỏ không có ý nghĩa thực tế, nhưng khi xét chất lượng xác suất thì **`Natural Prior` thắng rõ rệt cả Brier Score (`0.1810` vs `0.1845`) lẫn sai số hiệu chuẩn ECE (`0.0491` vs `0.0729`, thấp hơn gần 1.5 lần)**. Giữ xác suất gốc trung thực giúp em áp trực tiếp ngưỡng Bayes $\frac{1}{1+5}=0.167$ mà không cần hiệu chuẩn lại ạ."*

7. **"Vì sao `SMOTE 1.0` lại làm LightGBM tụt tới `−0.037` AUC trên bảng kết quả?"**
   > *"Dạ không gian đặc trưng `F2_safe` có `123` chiều, chứa rất nhiều cột nhị phân 0/1 (5 cờ KYC, One-Hot của bang/hãng xe/nhóm tín dụng). Khi SMOTE nội suy tuyến tính giữa hai khách hàng gần nhau, nó tạo ra các giá trị thập phân vô nghĩa (như `0.37` ở cờ có hộ chiếu hay bang) và làm nhiễu các giá trị Target Encoding, khiến cây quyết định chia nhánh vào vùng dữ liệu giả và học sai trên tập thật ạ."*

8. **"Vì sao `MLP` (Deep Learning) chỉ hòa `Logistic Regression` (`0.6525`) dù phức tạp hơn nhiều?"**
   > *"Dạ đây là hiện tượng kinh điển trên dữ liệu dạng bảng (Grinsztajn 2022): các quan hệ ngưỡng gãy khúc (như LTV, điểm tín dụng `<300` vs `≥300`, các cờ bất thường) rất hợp với phép cắt trục trực giao của GBDT, trong khi MLP chuẩn dễ bị trơn hóa ranh giới và phải học trên ma trận One-Hot thưa nên vừa tốn thời gian gấp `4.4×` vừa không vượt được tuyến tính đã tiền xử lý kỹ. Hướng cải thiện là dùng Entity Embeddings cho biến categorical hoặc kiến trúc TabNet/FT-Transformer ạ."*

9. **"Nếu tỷ lệ vỡ nợ tháng sau thay đổi mạnh (như cú sốc `20.6% → 25.6%` làm ECE tăng `30×`), làm sao sửa lỗi hiệu chuẩn đó khi triển khai thực tế?"**
   > *"Dạ có 2 cách chuẩn trong ngân hàng: (1) **Hiệu chuẩn lại hệ số chặn theo prior mới (Prior-shift log-odds adjustment)** bằng công thức dịch log-odds theo tỷ lệ vỡ nợ thực tế gần nhất (ví dụ cập nhật hàng tháng/mùa lễ hội), không cần train lại toàn bộ mô hình; (2) Theo dõi chỉ số **PSI (Population Stability Index)** và **ECE trượt theo tuần** để kích hoạt cảnh báo retrain sớm ạ."*

10. **"Ở Slide 15, biến cụ thể nào đứng đầu trong mô hình LightGBM, và mô hình hay dự đoán sai ở trường hợp nào?"**
    > *"Dạ theo bảng xếp hạng TreeSHAP chi tiết trong báo cáo (Figure 7–8), Top 5 biến đơn lẻ lớn nhất là: **`ltv`**, **`supplier_id__oof_te`** (rủi ro đại lý), **`Current_pincode_ID__oof_te`** (rủi ro mã vùng), **`bureau_score_clean`** (điểm tín dụng thật) và **`disbursed_amount`**. Về lỗi (Error Analysis): ở nhóm thin-file (`AUC 0.645` vs `0.683` ở nhóm có điểm), mô hình hay bị tín hiệu đại lý lấn át — ví dụ ca bỏ sót (FN) khách vỡ nợ nhưng mua ở đại lý rất uy tín (`SHAP −0.32`) nên bị chấm điểm thấp `0.11`, hoặc ca báo nhầm (FP) khách trả tốt nhưng mua ở đại lý/khu vực nhiều nợ xấu nên bị đẩy lên `0.42`. Đó chính là lý do em thiết kế **Tier 2 thẩm định con người** ở Slide 16 ạ."*

11. **"Hai con số ngưỡng `0.167` và `0.317` ở Slide 16 lấy từ đâu ra?"**
    > *"Dạ cả hai đều có cơ sở định lượng rõ ràng và được đóng băng trên tập Dev: $\tau_1 = 0.167$ là ngưỡng tối ưu **Bayes 5:1** ($\frac{1}{1+5}$) xuất phát từ tỷ lệ mất gốc `50% LGD` trên `10%` biên lợi nhuận; còn $\tau_2 = 0.317$ là phân vị cắt **Top-15% rủi ro cao nhất** chốt từ tập Dev để khớp với năng lực thẩm định/từ chối thực tế của ngân hàng ạ."*

12. **"Tại sao em chỉ dùng LightGBM/XGBoost mà không thử CatBoost?"**
    > *"Dạ trong phạm vi đồ án em đã bao phủ đủ 4 trường phái với 6 mô hình đại diện (`Logistic`, `DecisionTree`, `RandomForest`, `LightGBM`, `XGBoost`, `MLP`), và riêng 2 mô hình GBDT đã được tối ưu sâu 2 giai đoạn với Optuna TPE và OOF Target Encoding thống nhất để so sánh công bằng trên cùng không gian đặc trưng `F2_safe`. CatBoost (với Ordered Target Statistics nguyên bản) là hướng mở rộng rất phù hợp cho công việc tiếp theo ạ."*
