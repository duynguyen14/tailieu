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

### Người có trong hồ sơ nhưng chưa có tên

Nếu nguồn chỉ ghi “con gái” hoặc “sa fille”, giữ một APPLICANT riêng với
`identity_status: UNRESOLVED`. Anchor là entity `PERSON_REFERENCE` trỏ đúng mô tả
trong text và OCR/bbox; không biến mô tả thành `FULL_NAME`, không ghép người theo
quan hệ gia đình. Trường giới tính có thể có bằng chứng riêng ngay trên cùng cụm
từ; entity nhiều nhãn vẫn cần training view trước khi export gold.

Taxonomy bổ sung nhãn này phải khai báo phiên bản mới và giữ đầy đủ danh sách nhãn.
Reviewer chọn anchor ở mục **Anchor tên / hộ chiếu / mô tả người**. Chỉ đổi sang
CONFIRMED khi có anchor tên/số hộ chiếu thực sự trong nguồn. Bản được duyệt vẫn
không đủ điều kiện train khi danh tính còn UNRESOLVED.

Triển khai backend và frontend cùng thay đổi này trước khi nhập proposal sử dụng
PERSON_REFERENCE. Backend cũ chỉ chấp nhận anchor tên/hộ chiếu và sẽ từ chối đọc
bản nhãn mới. Không cần migration DB: taxonomy và annotation nằm trong payload
đã có phiên bản. Các proposal đã lưu giữ nguyên payload và lịch sử.

### Export trên SQL Server

Lọc bản đủ điều kiện train bằng biểu thức SQLAlchemy `training_eligible == true()`.
SQL Server nhận `= 1`; biểu thức `IS 1` không hợp lệ và từng làm endpoint export
báo lỗi. Cập nhật rồi khởi động lại backend annotation để áp dụng sửa lỗi. Export
rỗng là hợp lệ khi chưa có phiên bản HUMAN APPROVED đủ điều kiện; không nâng trạng
thái proposal ASSISTANT để tạo dữ liệu gold.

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

## Chuẩn bị nhãn đề xuất để train thử

`tools.prepare_grounded_kie_training` chỉ đọc snapshot JSONL và quyết định sửa đã
viết tường minh. Không đọc DB để tự suy luận/gán nhãn, không tải model và không
duyệt proposal. Mỗi quyết định phải chỉ đúng entity ID, nhãn, literal và SHA256
toàn payload nguồn. Bản sửa có ID mới và `parent_record_id`; nguồn text/OCR/bbox
giữ nguyên. Các đoạn bỏ khỏi phần học được lưu nguyên bằng chứng trong sidecar.

Ví dụ, với dữ liệu thật đã export ở máy thực hiện khảo sát:

```bat
python -m tools.prepare_grounded_kie_training ^
  --records output\kie_quality_20261203\source_records.jsonl ^
  --decisions output\kie_quality_20261203\manual_corrections.json ^
  --output-dir output\kie_training_preparation_20261203 ^
  --holdout-groups 40
```

Tool từ chối ghi đè thư mục output. Snapshot, quyết định và ảnh là dữ liệu riêng,
nằm trong `output/` hoặc `data/` đã gitignore; chuyển bằng kênh file hiện có,
không commit lên Git. Lệnh ví dụ chỉ chạy khi đã có hai file nguồn đó, không tự
sinh hồ sơ hoặc dữ liệu giả thay thế.

Các output:

- `records.jsonl`: proposal nguồn hoặc bản đã sửa, chưa phải gold.
- `corrections.jsonl`: chỉ các proposal sửa có parent để đối chiếu.
- `split_manifest.jsonl`: nhóm và split dự kiến. Cùng case, document, hash text,
  hash ảnh hoặc giá trị số hộ chiếu được LINK tường minh phải cùng split. Nhóm
  trùng do người khảo sát chỉ định cũng được giữ cùng split. Đây là nhóm chia
  dữ liệu, không hợp nhất danh tính hay tự ghép ứng viên.
- `review_queue.jsonl`: bộ kiểm tra cần duyệt đầy đủ và hồ sơ train chỉ cần
  đối chiếu những issue/đoạn loại đã liệt kê.
- `silver_supervision.jsonl`: các entity và quan hệ đề xuất còn dùng được; không
  có dữ liệu của validation/test. Loại entity nhiều nhãn/overlap/chưa căn chỉnh;
  loại RE chưa rõ, danh tính chưa xác định hoặc ứng viên chuẩn hóa mâu thuẫn.
  Chỉ giữ NO_LINK khi đã được gán tường minh. Vị trí chưa gán phải bỏ khỏi loss,
  không mặc định O; cặp quan hệ chưa gán không mặc định NO_LINK.
- `summary.json`: số lượng, fingerprint đầu vào và cấu hình seed.

Đây là bước chuẩn bị supervision, chưa phải dataset BIO/tensor đầu vào của
`train_kie_ser`. Adapter của model phải thực thi chính sách mask, xử lý span rời,
bbox và chia cửa sổ dài; không đưa JSONL này thẳng vào exporter SER cũ. Cần thêm
nhãn âm SER đáng tin cậy và bộ validation/test do người duyệt trước khi đánh giá
chất lượng model. Bộ kiểm tra dự kiến chưa có điểm số hoặc quyền dùng làm gold
cho đến khi người kiểm tra xác nhận; không tự coi cả bộ là đã duyệt.

Nếu muốn đưa các sửa đã xác nhận vào DB để xem ở giao diện review, dùng
`tools.publish_grounded_kie_corrections --source-records ... --decisions ...
--batch-id <UUID> --receipt <file-mới.json>`. Mặc định dry-run; `--execute` mới
append proposal ASSISTANT/PROPOSED trong một transaction. Tool kiểm nguồn live,
ảnh, OCR và các review head; nếu đã có human review hoặc proposal mới hơn thì
dừng để đối chiếu. Không ghi đè proposal, không tạo HUMAN review, chạy lại cùng
payload không nhân bản. Chọn đường dẫn receipt mới cho mỗi lần chạy.

Khi chuẩn bị một lần nữa sau các lượt duyệt mới, phải export lại phiên bản hiện
tại và tôn trọng split đã khóa; không tự chia lại train/test. Giữ nguyên manifest
đã dùng để tránh một hồ sơ test chuyển sang train ở lần chạy sau.

Validator nhận cả mã cảnh báo nguồn gốc lẫn mã có sẵn tiền tố
`SOURCE_REQUIRES_ATTENTION:`. Cảnh báo tên/số hộ chiếu OCR không được biến mất
chỉ vì khác cách viết mã. Cần push/pull và restart backend annotation để áp dụng
thay đổi validator; các bản proposal mới trong DB không yêu cầu restart model.

## Train thử khi chưa duyệt lại toàn bộ nhãn

Theo phương án thử nghiệm không yêu cầu review thêm trước khi train, dùng
`tools.export_grounded_kie_experiment` để chuyển snapshot/split đã khóa sang
dataset SER và RE. Không dùng exporter theo trang cũ để đọc proposal grounded.

```bat
python -m tools.export_grounded_kie_experiment ^
  --prepared-dir output\kie_training_preparation_20261203_final ^
  --storage-dir data\annotation_storage ^
  --output-dir data\training\kie_grounded_silver_v1
```

SER có `supervision_mask` riêng từng OCR segment. Nhãn O tại vị trí chưa biết chỉ
là placeholder, không tính loss/điểm. Collision trong OCR hoặc nhãn chưa rõ bị
mask; bbox segment được nội suy tuyến tính từ bbox OCR token, giữ bbox gốc trong
`source_segments`. Trainer chia cửa sổ có kiểm tra đủ word; cửa sổ không có nhãn
được bỏ để tránh loss NaN. Metric ghép về word trước khi chấm, không nối entity
qua khoảng chưa biết. Vì chỉ chấm vùng đã gán, F1 này không đo được false positive
ở vùng chưa gán và không phải F1 trích xuất đầu cuối. File dự đoán tất cả word
được lưu riêng để đối chiếu việc model đoán thừa. Đặc biệt, không có nhãn O được
giám sát trong thử nghiệm này: cần xem hạn chế về nhận diện ranh giới/entity
ngoài vùng đã gán trước khi cân nhắc dùng thật.

RE xuất đúng các cạnh LINK/NO_LINK tường minh. Baseline
`tools.train_grounded_kie_re` là MLP nhỏ học đặc trưng nguồn (nhãn entity, trường,
khoảng cách đến anchor, bbox/trang, ngữ cảnh từ đã hash), không dùng quyết định
quan hệ/giá trị chuẩn hóa làm feature. Chỉ dùng validation để chọn checkpoint và
ngưỡng. Báo cáo riêng cạnh applicant, nhiều người, khác trang và baseline luôn
LINK. Đây là đánh giá với entity/anchor có sẵn và các candidate đã gán, chưa phải
khả năng tìm người/entity hoặc bao phủ toàn bộ cặp chưa được gán.

Ví dụ trên Linux, chọn GPU thực sự đang trống và model gốc đã cache:

```bash
.venv-student/bin/python -m tools.train_kie_ser \
  --dataset-dir data/training/kie_grounded_silver_v1 \
  --output-dir output/kie_ser_grounded_silver_v1 \
  --model-dir /path/to/cached/layoutlmv3-base \
  --device gpu --gpus 1 --epochs 8 --batch-size 2 --offline

.venv-student/bin/python -m tools.train_grounded_kie_re \
  --dataset-dir data/training/kie_grounded_silver_v1 \
  --output-dir output/kie_re_grounded_silver_v1 --threads 4
```

Không lấy checkpoint fine-tuned cũ làm khởi tạo nếu chưa chứng minh các hồ sơ nó
đã học không trùng tập kiểm tra mới. Không đưa test trở lại train khi sửa nhãn.
Các số đo thử nghiệm luôn kèm metadata SILVER, phạm vi chấm và tỷ lệ word được
chấm; không đổi thành HUMAN APPROVED và không đưa model thử vào API production.
