# Duyệt SER/NER và RE theo hồ sơ trên Windows

Backend nằm trong repo `tailieu` (`EXTRACT_DOCUMENT`). Frontend nằm trong repo riêng
`D:\DocHochieu\Frontend\test-app`. Không dùng repo `cpu_only` cho chức năng này.

## Chuẩn bị code để push

Không có commit/push hoặc thay đổi dịch vụ server được thực hiện tự động. Có hai repo cần đưa code lên.

Backend cần các file mới:

- `app/api/grounded_kie_review_routes.py`
- `app/schemas/grounded_kie_review.py`
- `app/services/grounded_kie_review.py`
- `app/services/grounded_kie_validation.py`
- `config/kie_grounded_v1.schema.json`
- `tools/init_grounded_kie_review_db.py`
- `tests/test_grounded_kie_review.py`
- tài liệu này.

Và các thay đổi trong `app/main.py`, `app/db/models.py`, `requirements.txt`, `pyproject.toml`.

Frontend cần các file `grounded-kie-review.*` mới trong `src/app/core/models`,
`src/app/core/services`, `src/app/pages/kie-review`; thay đổi trong
`kie-review-page.component.ts`, `kie-review-page.component.html` và `src/app/app.routes.ts`.
Trang KIE cũ vẫn là dependency của trang mới, nên các file model/service/component KIE cũ cũng
phải có trong commit. Working tree frontend đã có nhiều module/chỉnh sửa chưa được commit từ trước;
đặc biệt `app.routes.ts` tham chiếu nhiều trang khác. Kiểm tra các dependency đó khi push.

Không dùng `git add .` một cách mặc định: không đưa `.env`, model, ảnh, bundle TAR,
thư viện hoặc `output/` lên Git. Dữ liệu nhãn thật đang ở DB, không cần commit lại năm hồ sơ.

## Backend trên server Windows

Tại thư mục repo backend trên server, ví dụ:

```bat
cd /d C:\Users\Administrator\Downloads\Doc_van_ban\tailieu
git pull origin main
.venv313\Scripts\python.exe -m pip install -r requirements.txt
.venv313\Scripts\python.exe -m tools.init_grounded_kie_review_db
```

Chỉ thêm dependency kiểm schema `jsonschema`, không cần tải model cho chức năng review.
Lệnh init tạo ba bảng nếu chưa có:

- `kie_grounded_annotation_records`: proposal bất biến, tương thích bảng pilot hiện có.
- `kie_grounded_review_revisions`: các phiên bản HUMAN dạng append-only.
- `kie_grounded_review_heads`: phiên bản hiện tại, kiểm soát ghi đồng thời.

Không sửa/xóa bảng proposal hiện có, không đổi các bảng KIE cũ, không duyệt nhãn tự động.
Việc khởi tạo này chỉ được chạy khi bạn thực hiện lệnh trên server.

Giữ cấu hình DB/ODBC hiện có trong `.env`. Để thấy batch pilot, API phải trỏ đúng
`DB_NAME=anotation_2` trên máy DB đã dùng. Không copy thông tin đăng nhập lên Git.
`ANNOTATION_STORAGE_DIR` phải trỏ đến thư mục tương đối dưới repo chứa các đường dẫn ảnh
`documents/<document_id>/pages/...` như snapshot đã lưu (thường `data/annotation_storage`).
Không thay ảnh khác vào cùng đường dẫn; API kiểm SHA256 trước khi hiển thị và duyệt.

Dừng đúng tiến trình annotation cũ nếu cổng 8300 đang dùng, rồi khởi động lại bằng cách hiện có,
hoặc chạy trực tiếp:

```bat
.venv313\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8300 --workers 1
```

Đây là backend annotation đang có thêm route mới. Không cần dừng dịch vụ MRZ/production khác.
Request review chỉ đọc/lưu nhãn, không gọi lại OCR/LLM. Cấu hình preload của ứng dụng cũ vẫn
giữ nguyên; module review mới không tải model.

Kiểm tra từ server:

```bat
curl.exe http://127.0.0.1:8300/api/v1/grounded-kie-review/batches
```

Batch pilot mới: `801d8aca-702e-4fe4-a71a-629e68e5b1c7`, có 5 hồ sơ. Batch cũ cũng còn trong
danh sách để đối chiếu. Nếu báo 503, kiểm DB/ODBC và lệnh init. Nếu không thấy batch,
kiểm đúng DB, không chạy lại tool sinh nhãn.

## Frontend trên Windows

Trong repo frontend trên server (đường dẫn có thể khác máy local):

```bat
git pull origin main
npm ci
npm run build
```

Triển khai thư mục build theo cách IIS/static hosting hiện tại. Hoặc chạy development
`npm start -- --host 0.0.0.0` nếu đang dùng ng serve. Không đổi sang cổng production 8002:
review dùng `annotationApiBaseUrl` trong `src/environments/environment.ts`.
Cấu hình local hiện là `http://192.168.10.42:8300/api/v1`; kiểm lại địa chỉ thực tế của server.
CORS của backend phải cho phép origin frontend đang dùng. Không thay thông tin API key hiện có
và không đưa file cấu hình chứa key lên Git chỉ để triển khai tính năng này.

Danh sách mã và kiểm tra chuẩn hóa dùng cùng `PRODUCTION_CATALOG_PATH` với cấu hình
nghiệp vụ của backend (mặc định `config/business_catalog.v1.json`). Đổi file danh mục thì
khởi động lại backend để làm mới cache.

Mở `/kie-review` hoặc tab **Review KIE SER/RE**, chọn **Bộ nhãn hồ sơ mới**.
Chế độ **SER / RE theo trang (cũ)** vẫn có trong cùng màn hình.

## Cách duyệt

1. Chọn batch và hồ sơ. Chọn trang ảnh; bấm entity để highlight đoạn text nguyên bản và OCR/bbox.
2. Đối chiếu nhãn; sửa giá trị trong phần chuẩn hóa thay vì sửa text nguồn. Danh mục chỉ nhận mã.
3. Một entity có thể gán cho nhiều người bằng nhiều relation. Chọn rõ `LINK`, `NO_LINK`,
   hoặc `UNRESOLVED`; không tự biến cặp chưa duyệt thành liên kết âm.
4. Có thể tạo entity từ đoạn OCR chọn bằng chuột. Nếu text lặp, chọn chính xác vị trí xuất hiện;
   giao diện không lấy vị trí đầu tiên một cách mặc định. Bbox vẫn là bbox token nguồn.
5. Muốn sửa span entity hiện có, thêm các fragment rồi chọn **Thay span entity đang chọn**.
   ID/anchor được giữ, nhưng các liên kết chuyển sang UNRESOLVED và giá trị chuẩn hóa trở về
   PROPOSED để người duyệt kiểm lại. Không tự gán người hay tự sửa ngữ nghĩa.
6. Kiểm anchor định danh từng người, coverage SER/RE từng trang và cảnh báo nguồn.
7. Nhập tên reviewer, chọn **Lưu nháp**. Lưu nháp tạo phiên bản HUMAN DRAFT, chưa duyệt.
8. Sau khi xem các vấn đề của bản nháp, đánh dấu đã đọc cảnh báo rồi **Xác nhận duyệt**.
   Từ chối cần ghi lý do. Entity/quan hệ rỗng cần xác nhận riêng, không duyệt ngầm.

Mỗi lần lưu tạo phiên bản mới. Bản ASSISTANT và các bản HUMAN cũ không bị ghi đè.
Khi có người khác lưu trước, API trả 409; giao diện giữ bản đang sửa và yêu cầu tải lại.
Lịch sử có thể mở xem dưới dạng JSON readonly, không thay nội dung đang sửa.

**APPROVED không đồng nghĩa với đủ điều kiện train.** Hồ sơ còn UNRESOLVED, mâu thuẫn,
coverage chưa đầy đủ, thiếu chuẩn hóa, nhiều nhãn/overlap chưa có training view, hoặc lỗi nguồn
vẫn được duyệt có cảnh báo nhưng không vào export gold. Không xóa cảnh báo nguồn gốc để bật
training; ghi cách xử lý trong review note. Nút tải JSONL chỉ lấy phiên bản mới nhất vừa
APPROVED vừa đủ điều kiện. Đây là canonical annotation JSONL, chưa phải tensor/BIO dataset
cho LayoutLM/SER/RE và không tự train hay tự sinh thêm nhãn.

## Kiểm thử local

Chạy backend tests với `DATABASE_URL=sqlite:///:memory:`, `MODEL_BACKEND=mock`,
`AUTO_CREATE_DB=false`, `PRODUCTION_EXTRACTION_ENABLED=false` để không chạm DB/model thật.

```bat
.venv\Scripts\python.exe -m pytest tests/test_grounded_kie_review.py tests/test_kie_review.py tests/test_export_kie_ser_dataset.py -q
```

Frontend:

```bat
npx ngc --project tsconfig.app.json --noEmit --incremental false
npx ng test --watch=false --browsers=ChromeHeadless --include=src/app/pages/kie-review/grounded-kie-review.component.spec.ts
```

Fixture trong unit tests chỉ kiểm code/schema; không phải hồ sơ benchmark hay dữ liệu train giả.
