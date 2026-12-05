# Hệ hỗ trợ quyết định chế độ ăn dựa trên mức độ béo phì và chế độ sinh hoạt

Nhóm 9 – Hệ hỗ trợ quyết định (NT25CTH)

## Cấu trúc

```
obesity_dss/
├── app.py                      # Giao diện Streamlit (5 chức năng)
├── dss/
│   ├── config.py               # Các giả định & tham số (chỉnh tại đây)
│   ├── nutrition.py            # BMI, BMR (Mifflin), TDEE, mục tiêu, kiểm tra đối tượng
│   ├── classifier.py           # Nạp mô hình, dự đoán, giải thích theo luật
│   ├── food_data.py            # Nạp danh mục thực phẩm
│   └── optimizer.py            # Tối ưu thực đơn bằng ILP (PuLP + CBC), chẩn đoán vô nghiệm
├── ml/
│   ├── prepare_food_catalog.py # Làm sạch food_dataset.csv -> data/food_catalog.csv
│   └── train_model.py          # Huấn luyện & so sánh 3 thuật toán, BMI baseline, giải thích
├── data/
│   ├── food_catalog.csv        # Danh mục thực phẩm đã làm sạch (sinh tự động)
│   ├── extra_foods.csv         # Món bổ sung (rau củ quả), có ghi nguồn
│   └── obesity.csv             # BỘ UCI – bạn tự tải về, xem bên dưới
├── models/                     # Mô hình và bảng kết quả sau khi huấn luyện
├── tests/test_scenarios.py     # Các trường hợp thử nghiệm
└── requirements.txt
```

## Cài đặt & chạy

```bash
pip install -r requirements.txt

# 1. Làm sạch dữ liệu thực phẩm (đã chạy sẵn, chạy lại nếu sửa food_dataset.csv)
python ml/prepare_food_catalog.py --input /đường/dẫn/food_dataset.csv

# 2. Tải bộ UCI "Estimation of obesity levels based on eating habits and physical condition"
#    https://archive.ics.uci.edu/dataset/544/...  -> lưu thành data/obesity.csv
#    (file gốc: ObesityDataSet_raw_and_data_sinthetic.csv)
python -m ml.train_model --data data/obesity.csv            # thêm --xgboost nếu đã cài xgboost

# 3. Chạy ứng dụng
streamlit run app.py

# 4. Chạy thử nghiệm
python -m tests.test_scenarios
```

Nếu chưa huấn luyện mô hình, ứng dụng vẫn chạy: chức năng 1 chỉ hiển thị đánh giá theo BMI, các chức năng 2–5 hoạt động bình thường.

## Ánh xạ với góp ý của cô

| Yêu cầu của cô | Vị trí trong hệ thống |
|---|---|
| Phân tích dữ liệu, tiền xử lý, 3 thuật toán, Accuracy/Precision/Recall/Macro-F1 | `ml/train_model.py`, bảng trong `models/metrics_summary.csv` và mục 1 của app |
| So sánh có/không có chiều cao, cân nặng; đối chiếu BMI | `train_model.py` (variants + baseline BMI) |
| SHAP hoặc Feature Importance | Permutation importance: `models/feature_importance_*.csv` |
| Chức năng 1: đánh giá tình trạng cân nặng | Trang 1 |
| Chức năng 2: nhu cầu dinh dưỡng theo 3 mục tiêu | Trang 2, `dss/nutrition.py` |
| Chức năng 3: đề xuất thực đơn | Trang 3 |
| Chức năng 4: tối ưu & so sánh, thông báo nguyên nhân khi vô nghiệm | Trang 3, `dss/optimizer.py` |
| Chức năng 5: What-if | Trang 4 |
| Trường hợp thử nghiệm | `tests/test_scenarios.py` |
| Giới hạn đối tượng người trưởng thành khỏe mạnh | `dss/nutrition.py::check_eligibility` |

## Điểm cần nhóm hoàn thiện trước khi nộp

1. **Giá tiền:** cột `price_vnd_per_100g` hiện là giá **ước tính theo nhóm** (đánh dấu `price_is_placeholder = True`). Cần khảo sát giá thật (chợ/siêu thị) và ghi rõ cách xác định, như cô yêu cầu.
2. **Giá trị dinh dưỡng rau củ quả** trong `extra_foods.csv` là giá trị tham khảo, cần đối chiếu trực tiếp trên https://fdc.nal.usda.gov/ và ghi nguồn cụ thể.
3. **Thực đơn theo bữa:** hiện mô hình tối ưu theo **một ngày**, chưa chia sáng/trưa/tối. Có thể mở rộng bằng biến `x[i,m]` theo bữa; đây là bước tiếp theo.
4. **Chạy kiểm thử:** thư mục này được xây dựng và kiểm tra logic ràng buộc trong môi trường không cài được PuLP; hãy chạy `python -m tests.test_scenarios` trên máy của nhóm để xác nhận.
5. **Dữ liệu tổng hợp:** khoảng 77% bản ghi UCI là dữ liệu tổng hợp, cần nêu rõ trong báo cáo về giới hạn của mô hình.

## Miễn trừ trách nhiệm

Hệ thống chỉ mang tính tham khảo cho đồ án, không thay thế chẩn đoán của bác sĩ hay tư vấn của chuyên gia dinh dưỡng. Không áp dụng cho trẻ em, phụ nữ mang thai hoặc người có bệnh lý cần chế độ riêng.
