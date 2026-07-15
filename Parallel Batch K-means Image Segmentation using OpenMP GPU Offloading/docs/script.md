# Kịch bản thuyết trình (25 phút) — Parallel Batch K-means Image Segmentation using OpenMP GPU Offloading

> Bám sát 21 slide của `presentation.pptx`. Xưng **"em"**. Phần in *nghiêng* là chỉ dẫn
> sân khấu (không đọc). Các câu **nối** giữa slide giúp bài nói liền mạch.
> Tổng ~27 phút (khớp 22 slide của presentation.pptx) — có gợi ý rút về 25 ở bảng canh giờ cuối file.

---

## Slide 1 — Trang bìa  *(~0.5')*

Em chào thầy/cô và cả lớp. Đề tài của em là **"Parallel Batch K-means Image Segmentation
using OpenMP GPU Offloading"** — tức là song song hóa bài toán phân đoạn ảnh bằng thuật toán
K-means, chạy trên cả CPU và GPU thông qua OpenMP.

*(Chỉ vào 4 ảnh dưới trang bìa)* Đây là kết quả thực tế mà chương trình của em tạo ra: từ
một ảnh gốc, K-means chia nó thành các vùng màu — số vùng tăng dần từ 4, 8, đến 16 cụm.

Điều em muốn cả lớp giữ trong đầu suốt bài nói không phải câu hỏi *"GPU có nhanh hơn không"*,
mà là một câu hỏi sâu hơn — và em sẽ trả lời nó ở cuối bài.

**→** Trước hết, em xin đi qua bố cục bài trình bày.

---

## Slide 2 — Nội dung trình bày  *(~0.5')*

Bài của em gồm ba phần. **Phần A** đặt vấn đề và phân tích: vì sao K-means lại tốn tính toán,
và bài toán này song song được ở chỗ nào. **Phần B** là phần trọng tâm — em giải quyết bài
toán qua bốn phiên bản, mỗi bản vận dụng một phần lý thuyết OpenMP đã học. **Phần C** là thực
nghiệm và đánh giá kết quả.

Và câu hỏi xuyên suốt — cái em vừa nhắc — là: ***"Khi nào GPU offload thực sự có lợi, và cơ
chế nào quyết định điều đó?"***

**→** Bắt đầu Phần A.

---

## Slide 3 — Phần A  *(~0.2')*

*(Slide chuyển màu)* Phần A — Đặt vấn đề và phân tích bài toán.

---

## Slide 4 — Đặt vấn đề  *(~1.5')*

Phân đoạn ảnh là một bước nền của thị giác máy tính: chia ảnh thành những vùng đồng nhất để
máy có thể nhận dạng, nén, hay phân tích. K-means là cách làm đơn giản và trực quan nhất cho
việc này.

Nhưng đơn giản không có nghĩa là rẻ. *(Chỉ vào con số)* Một ảnh 4096×4096 là gần **17 triệu
pixel**. Mỗi vòng lặp của K-means phải đem *từng pixel* so với *từng tâm cụm*, rồi lặp lại
nhiều vòng. Khối lượng phép tính là 17 triệu nhân với K nhân với số vòng — rất lớn.

Điểm may mắn là: các pixel gần như độc lập với nhau, nên bài toán có **song song tự nhiên ở
mức pixel**. Đó chính là lý do nó là ví dụ lý tưởng để nghiên cứu OpenMP trên cả CPU và GPU.

Và như đã nói, câu hỏi của em không dừng ở "GPU nhanh hơn không" — mà là **khi nào** và **cơ
chế nào** khiến việc đưa lên GPU thực sự có lợi.

**→** Để trả lời, trước tiên phải hiểu thuật toán làm gì.

---

## Slide 5 — Thuật toán K-means cho phân đoạn ảnh  *(~1.5')*

K-means gom N điểm dữ liệu thành K cụm, sao cho tổng bình phương khoảng cách từ mỗi điểm tới
tâm cụm của nó là nhỏ nhất — đại lượng này gọi là **SSE**, hay inertia. Áp vào ảnh thì mỗi
pixel là một điểm; sau khi phân cụm xong, em tô mỗi pixel bằng màu của tâm cụm nó thuộc về,
và thu được ảnh đã phân vùng.

*(Chỉ vào lưới 4 ảnh)* Cả lớp nhìn ví dụ này sẽ thấy rõ vai trò của K. Với **K=4**, chỉ có 4
cụm, nên hình tròn xám ở giữa bị hút vào cụm gần nhất — không đủ cụm dành riêng cho nó. Tăng
lên **K=8** rồi **K=16**, vùng xám tách ra thành vùng riêng, và các cụm dư bắt được cả những
chuyển sắc mịn trong từng vùng. K càng lớn, phân đoạn càng chi tiết, SSE càng giảm.

**→** Vậy mỗi pixel được mô tả bằng gì để K-means gom cụm? Đó là phần tiếp theo.

---

## Slide 6 — Biểu diễn đặc trưng & tiền xử lý  *(~1.3')*

Mỗi pixel em biểu diễn bằng một vector **5 chiều: [R, G, B, x, y]** — ba giá trị màu và hai
tọa độ vị trí.

Vì sao lại thêm tọa độ x, y? *(Nhấn)* Nếu chỉ dùng màu, hai vùng cùng màu nhưng nằm ở hai góc
xa nhau của ảnh sẽ bị gộp làm một cụm. Thêm vị trí giúp cụm có **tính liền vùng không gian** —
phân đoạn ra "vùng" đúng nghĩa hơn.

Nhưng có một chi tiết nhỏ mà quyết định: em **bắt buộc phải chuẩn hóa cả 5 chiều về [0,1]**.
Nếu để R, G, B trong khoảng 0–255 còn x, y trong 0–1, thì tọa độ gần như vô nghĩa, khoảng cách
bị màu chi phối hoàn toàn. Sau khi đưa về cùng thang, em dùng thêm một tham số `spatial_weight`
để chỉnh mức ảnh hưởng của vị trí so với màu.

**→** Đã có dữ liệu, giờ đến phần phân tích quan trọng nhất: bài toán song song ở đâu.

---

## Slide 7 — Hai bước, hai bài toán song song khác nhau  *(~1.5')*

Mỗi vòng lặp K-means gồm đúng hai bước, và điều em muốn nhấn mạnh là: *chúng là hai bài toán
song song hoàn toàn khác nhau.*

*(Chỉ thẻ xanh)* Bước thứ nhất — **Assign** — gán mỗi pixel vào tâm gần nhất. Ở đây mỗi pixel
độc lập tuyệt đối, không đụng chạm gì đến pixel khác. Đây là kiểu **song song hoàn hảo** —
tiếng Anh gọi là *embarrassingly parallel*: cứ một luồng, hoặc một GPU-thread, lo một pixel.
Đây chính là phần mà GPU thích nhất.

*(Chỉ thẻ cam)* Bước thứ hai — **Update** — tính lại mỗi tâm bằng trung bình các pixel trong
cụm. Vấn đề nằm ở đây: nhiều pixel cùng một cụm sẽ cùng cộng dồn vào *chung một ô nhớ*. Nếu
song song ngây thơ, ta có **race condition** — tranh chấp ghi. Đây là nơi phải vận dụng lý
thuyết đồng bộ hóa: **reduction** hoặc **atomic**.

*(Nhấn câu chốt dưới)* Nói ngắn gọn: **Assign thì dễ; Update mới là nơi thể hiện hiểu biết về
đồng bộ hóa.** Toàn bộ Phần B tiếp theo xoay quanh việc giải quyết đúng hai bước này.

**→** Chuyển sang Phần B.

---

## Slide 8 — Phần B  *(~0.2')*

*(Slide chuyển màu)* Phần B — Giải quyết bài toán qua bốn phiên bản. Đây là phần chính.

---

## Slide 9 — Chiến lược: 4 phiên bản tăng dần  *(~1.2')*

Em không viết một bản duy nhất, mà xây **bốn phiên bản tăng dần**, và đây là chủ ý: mỗi bản
chỉ thêm *một* yếu tố, để em đo được chính xác yếu tố đó đóng góp bao nhiêu.

**V1** là bản tuần tự — làm mốc so. **V2** thêm song song trên CPU bằng OpenMP. **V3** đưa lên
GPU nhưng cố tình làm đơn giản. **V4** là bản GPU tối ưu. Em sẽ giải thích từng bản ngay sau
đây.

Một điểm về **tính công bằng** *(chỉ vào dải dưới)*: cả bốn bản dùng chung cách khởi tạo tâm
cụm với cùng một seed cố định. Nhờ vậy, chênh lệch thời gian *chỉ* đến từ song song hóa, chứ
không phải do điểm xuất phát khác nhau — và kết quả phân cụm của bốn bản giống hệt nhau, khớp
100%. Điều này làm mọi so sánh tốc độ về sau đều hợp lệ.

**→** Trước khi song song hóa, ta cần thấy rõ lõi thuật toán. Em lấy bản V1 làm ví dụ.

---

## Slide 10 — Từ thuật toán đến code (bản V1)  *(~2.0')*

*(Chỉ vào khối code)* Đây là toàn bộ lõi K-means trong bản tuần tự. Em cố ý cho cả lớp xem
code này vì *mọi bản sau chỉ là song song hóa đúng hai vòng lặp ở đây thôi.*

Đọc từ trên xuống: vòng ngoài `it` lặp cố định số vòng. Bên trong là hai khối.

Khối **Assign** — ba vòng lồng nhau: vòng **(A)** duyệt từng *pixel*, vòng **(B)** duyệt từng
*tâm*, và vòng **(C)** cộng chênh lệch trên cả *5 chiều* để ra khoảng cách. Với mỗi pixel, em
giữ lại tâm có khoảng cách nhỏ nhất rồi ghi vào `lab[p]`.

Khối **Update** — quét toàn ảnh, cộng đặc trưng mỗi pixel vào `sum` của cụm nó thuộc về và
tăng biến đếm, rồi cuối cùng chia ra để được tâm mới.

*(Chỉ hai thẻ chú thích bên phải — đây là phần đắt nhất của slide)* Bây giờ, nhìn vào code là
em thấy ngay **bản đồ song song hóa** của cả đồ án:

Thứ nhất, **dòng (A)** — vòng theo pixel, độc lập nhau — sẽ trở thành `parallel for` trên CPU,
hoặc `target` trên GPU.

Thứ hai, **dòng em đánh dấu "RACE"** — nơi nhiều pixel cùng cụm cùng ghi vào `sum` — chính là
chỗ đẻ ra tranh chấp, và là nơi cần **reduction hoặc atomic**.

*(Nhấn)* Hai nhận xét này là chìa khóa. Ba slide tiếp theo chỉ đơn giản là hiện thực hóa đúng
hai nhận xét đó, trên phần cứng khác nhau.

**→** Bắt đầu với CPU — bản V2.

---

## Slide 11 — V2: OpenMP CPU  *(~1.8')*

*(Chỉ dòng pragma)* V2 song song hóa vòng assign bằng một dòng `#pragma omp parallel for`. Em
gộp luôn phần tích lũy vào cùng vòng đó, nên chỉ phải quét ảnh một lần thay vì hai.

Còn vấn đề race ở bước update, em giải bằng **array reduction** — hai mệnh đề `reduction` trên
hai mảng tổng và đếm. Cơ chế của nó là: OpenMP cấp cho *mỗi luồng* một bản sao riêng của mảng
tổng; các luồng cộng vào bản riêng mà không đụng nhau, đến cuối vòng OpenMP tự gộp tất cả lại.

*(Nhấn — đây là điểm em muốn cả lớp nhớ)* Vì sao reduction hợp với CPU? Vì CPU chỉ có khoảng
**28 luồng**, nên chỉ có 28 bản sao — chi phí gộp lại không đáng kể. Đổi lại, ta tránh được
hoàn toàn việc tranh chấp khóa.

Kết quả: V2 đạt **khoảng 12 đến 13 lần** nhanh hơn bản tuần tự trên ảnh lớn, và nhãn khớp V1
100% — chứng minh reduction vừa nhanh vừa đúng. *(Chỉ hàng chip dưới)* Ở bản này em đã vận dụng
work-sharing, data sharing, và trọng tâm là reduction.

*(Câu foreshadow quan trọng)* Xin cả lớp nhớ chi tiết "reduction hợp với CPU" này — vì lát nữa
trên GPU, mọi thứ sẽ lật ngược lại.

**→** Giờ đưa bài toán lên GPU.

---

## Slide 12 — V3: OpenMP GPU basic (naive)  *(~1.8')*

*(Chỉ pragma)* V3 offload bước assign lên GPU bằng `target teams distribute parallel for` —
mô hình một GPU-thread lo một pixel, đúng như nhận xét ở slide code.

Nhưng em cố tình làm bản này **naive**: mỗi vòng lặp, dữ liệu pixel được copy lên GPU rồi nhãn
được copy trả về, còn bước update thì tạm để trên CPU.

*(Nhấn — vì sao lại cố ý làm dở)* Đây không phải sự cẩu thả, mà là *thiết kế thí nghiệm*. Mục
đích của V3 là **cô lập và bộc lộ chi phí truyền dữ liệu** giữa CPU và GPU. Và bằng chứng rất
rõ: throughput của V3 gần như **phẳng** — quanh 230 triệu pixel-iteration mỗi giây — bất kể
ảnh to hay nhỏ. Điều đó nói lên rằng V3 không bị chặn bởi *tính toán*, mà bị chặn bởi *việc di
chuyển dữ liệu*.

Về lý thuyết, ở đây em vận dụng target offloading, mô hình teams/threads, và data mapping giữa
host với device.

*(Câu nối quan trọng)* Chính vì V3 phơi bày được nút thắt, nó trở thành *nền tương phản* để em
chứng minh giá trị của bản tối ưu tiếp theo.

**→** Sửa đúng hai nút thắt đó, ta có V4.

---

## Slide 13 — V4: OpenMP GPU optimized  *(~1.8')*

V4 giải quyết cả hai vấn đề của V3.

*(Chỉ pragma)* Thứ nhất, em bọc toàn bộ vòng lặp trong `#pragma omp target data`. Nhờ vậy, dữ
liệu pixel được copy lên GPU **đúng một lần** lúc đầu và **thường trú** trên đó suốt quá trình,
thay vì copy đi copy lại mỗi vòng.

Thứ hai, em đưa *cả* bước update lên GPU luôn, nên không còn phải copy nhãn về CPU và cũng
không còn bước update tuần tự. Việc cộng dồn theo cụm trên GPU, em chống race bằng
`#pragma omp atomic` ngay trên thiết bị.

Kết quả: V4 nhanh hơn V3 khoảng **1,6 lần** trên ảnh lớn. Về lý thuyết, đây là nơi thể hiện
`target data`, khái niệm dữ liệu thường trú trên device, và đồng bộ hóa bằng atomic.

*(Câu nối gợi tò mò)* Nhưng ở bước update trên GPU này, em đã đứng trước một lựa chọn thú vị:
dùng atomic, hay dùng reduction giống như V2? Câu trả lời khiến em khá bất ngờ.

**→** Đó là phát hiện ở slide tiếp theo.

---

## Slide 14 — Phát hiện: atomic > array-reduction trên GPU  *(~1.5')*

Ở V4, em đã thử *cả hai* cách cho bước update và đo thực tế trên ảnh 4096.

*(Chỉ thẻ trái)* Nếu dùng **array-reduction** trên GPU, trình biên dịch nvc++ phải cấp một bản
sao mảng tổng cho *mỗi team* — mà GPU có tới *hàng nghìn* team. Cấp phát ngần ấy bản rồi gộp
lại theo cây là cực kỳ tốn kém. Kết quả chỉ đạt **1,4 lần**.

*(Chỉ thẻ phải)* Ngược lại, **atomic** chỉ khóa từng phép cộng vào khoảng K nhân F ô nhớ.
Đơn giản hơn nhiều, và đạt **6,2 lần** — nhanh gấp hơn bốn lần so với reduction.

*(Nhấn câu chốt — gọi lại lời hứa ở slide 11)* Đây là điểm em thấy thú vị nhất về mặt cơ chế.
Cả lớp còn nhớ ở V2 em nói *reduction hợp với CPU* chứ? Thì đây: **trên CPU reduction thắng,
nhưng trên GPU atomic thắng.** Cùng một bài toán, chỉ khác phần cứng, là lựa chọn cơ chế đồng
bộ đã phải đảo ngược — vì cái giá của reduction bùng nổ theo số đơn vị song song.

**→** Đã có đủ bốn phiên bản. Giờ em đánh giá chúng bằng số liệu. Chuyển sang Phần C.

---

## Slide 15 — Phần C  *(~0.2')*

*(Slide chuyển màu)* Phần C — Thực nghiệm và đánh giá kết quả.

---

## Slide 16 — Thiết lập thực nghiệm  *(~1.0')*

Về môi trường: em chạy trên một CPU **28 luồng** khá mạnh, và GPU là **RTX 2000 Ada 16GB**,
compute capability 8.9. Bản GPU biên dịch bằng **nvc++ 26.3** trong WSL2 Ubuntu, còn bản CPU
bằng g++.

Em thiết kế hai nhóm thí nghiệm, đều chạy 30 vòng. Nhóm **SIZE**: giữ K=8, đổi kích thước ảnh
từ 512 đến 4096. Nhóm **K**: giữ ảnh 2048, đổi số cụm K từ 4 đến 32.

*(Chỉ callout bên phải)* Và trước khi nói về tốc độ, em nhấn về tính đúng: **cả bốn bản khớp
V1 100%**, SSE trùng khớp. Chỉ ở K=32 lệch đúng 0,001% do thứ tự cộng số thực khác nhau giữa
các luồng — không phải sai thuật toán. Nghĩa là mọi so sánh tốc độ sau đây đều đứng trên nền
kết quả *đúng*.

**→** Bắt đầu với nhóm SIZE.

---

## Slide 17 — Kết quả: Experiment SIZE (K=8)  *(~1.5')*

*(Chỉ biểu đồ)* Đây là speedup khi tăng kích thước ảnh, với K cố định bằng 8.

Điều đầu tiên cả lớp thấy: đường **xanh dương của V2 — CPU — vọt lên trên**, đạt khoảng 12
lần, trong khi hai đường GPU nằm thấp, khoảng 2 đến 2,7 lần.

Vì sao? Vì với K nhỏ, mỗi pixel chỉ so với vài tâm — rất ít tính toán, chủ yếu là đọc ghi bộ
nhớ. Bài toán ở chế độ **memory-bound**. Mà CPU 28 luồng có băng thông bộ nhớ rất cao, nên nó
thắng. Hai bản GPU giữ throughput gần như phẳng — dấu hiệu của việc bị chặn bởi truyền dữ liệu.

Cần nói cho công bằng: **V4 luôn nhỉnh hơn V3**, nhờ giữ dữ liệu thường trú trên GPU. Nhưng ở
chế độ memory-bound này, ngay cả V4 cũng chưa vượt được CPU.

*(Câu nối — mở nút thắt)* Vậy chẳng lẽ GPU thua? Chưa hẳn. Nãy giờ em mới chỉ đổi *kích thước*.
Hãy xem điều gì xảy ra khi em đổi *số cụm K*.

**→** Đây là slide quan trọng nhất của cả bài.

---

## Slide 18 — Kết quả: Experiment K, điểm giao  *(~2.2')*

*(Để cả lớp nhìn biểu đồ vài giây trước khi nói)* Đây là speedup khi tăng K, trên ảnh 2048.

Hãy nhìn đường **xanh lá của V4**. Ở K=4, K=8, nó vẫn nằm dưới đường xanh dương của CPU. Nhưng
khi K tăng lên, nó *dốc lên rất nhanh*, và tại **K=32, nó cắt lên trên đường CPU** — V4 đạt
**15,6 lần**, vượt qua V2 ở mức 12,2 lần.

*(Giải thích cơ chế — phần cốt lõi)* Vì sao có điểm giao này? Vì khi K tăng, mỗi pixel phải so
với ngày càng nhiều tâm — khối lượng *tính toán* trên mỗi pixel tăng vọt. Bài toán chuyển từ
**memory-bound** sang **compute-bound**. Và ở chế độ compute-bound, GPU với hàng nghìn nhân
tính toán mới thực sự phát huy sức mạnh.

*(Nhấn — trả lời câu hỏi đầu bài)* Điểm giao này chính là **câu trả lời cho câu hỏi em đặt ra
ngay từ đầu**: GPU offload có lợi *khi bài toán đủ nặng về tính toán*. Nó là một **ngưỡng
workload**, chứ không phải chuyện "GPU luôn nhanh hơn".

*(Chốt về mặt khoa học)* Và em muốn nói thêm: ngay cả việc GPU *thua* ở K nhỏ cũng là một kết
quả *mong muốn*, chứ không phải thất bại — vì chính nó *chứng minh* được luận điểm rằng hiệu
quả của offload phụ thuộc vào cường độ tính toán. Một kết quả có điểm giao thuyết phục hơn
nhiều so với việc GPU thắng ở mọi trường hợp.

**→** Nhưng *vì sao* lại có điểm giao đó? Em xin nhìn thẳng vào năng lực phần cứng của chính máy này.

---

## Slide 19 — So sánh năng lực tính toán: CPU vs GPU của máy  *(~2')*

*(Chỉ bảng bên trái)* Đây là thông số của đúng hai con chip trong máy em chạy. Về mặt lý
thuyết, GPU mạnh hơn hẳn: tốc độ tính toán tối đa cao gấp khoảng **sáu lần**, và tốc độ đọc
ghi bộ nhớ nhanh gấp khoảng **ba lần**. Đáng chú ý là GPU chỉ ăn 70 watt, còn CPU tới 125 watt.

Vậy tại sao ở K nhỏ GPU vẫn thua? *(Chỉ biểu đồ bên phải)* Biểu đồ này trả lời — nó cho thấy
**tốc độ tính toán thực tế đạt được** của mỗi bên khi tăng số cụm K. Đường CPU màu xanh dương
gần như **nằm ngang** — nó đạt hiệu suất ngay từ đầu nhưng cũng chạm trần rất sớm. Còn đường
GPU màu xanh lá thì **leo dần đều**: K càng lớn, GPU chạy càng hiệu quả, và tới K=32 thì nó
**vượt lên trên** CPU.

*(Chỉ hộp “Cách hiểu đơn giản”)* Nói bằng lời cho dễ hình dung: khi số cụm nhỏ, mỗi điểm ảnh
chỉ có rất ít việc để tính, nên GPU chưa kịp phát huy — thời gian chủ yếu tốn vào điều phối và
chuyển dữ liệu, và CPU thắng. Khi số cụm lớn lên, mỗi điểm ảnh phải so với nhiều tâm hơn, lúc
đó GPU mới thật sự chạy hết công suất và vượt CPU.

🎯 Nói cách khác, GPU giống một cỗ máy lớn: phải có **đủ việc** thì mới bõ công khởi động. Và
thêm một điểm: ở K=32, GPU đạt tốc độ cao hơn dù chỉ tiêu thụ hơn nửa điện năng của CPU — tức
là còn thắng cả về **hiệu năng trên mỗi watt**.

**→** Từ toàn bộ kết quả trên, em rút ra vài điểm thảo luận.

---

## Slide 20 — Thảo luận  *(~1.5')*

Ba nhận xét chính.

**Một** *(chỉ thẻ 1)*: vì sao ảnh nhỏ hoặc K nhỏ thì GPU thua? Vì overhead cố định — khởi tạo
context và truyền dữ liệu — lấn át phần tính toán vốn còn ngắn.

**Hai** *(chỉ thẻ 2)*: vì sao V4 vượt hẳn V3? Nhờ đúng hai thay đổi — bỏ việc copy pixel mỗi
vòng, và đưa bước update lên GPU. *(Chỉ biểu đồ cột)* Cột bên phải cho thấy ở ảnh 4096 với K=8,
CPU vẫn dẫn — đúng với vùng memory-bound.

**Ba** *(chỉ thẻ 3)*: cần trung thực về bối cảnh phần cứng. Máy của em có CPU rất mạnh còn GPU
thuộc phân khúc tầm thấp. Nghĩa là vạch xuất phát vốn đã nghiêng về CPU — nên việc V4 vẫn vượt
được ở K lớn càng *có ý nghĩa*. Trên một máy CPU yếu hơn hoặc GPU khỏe hơn, ngưỡng thắng của
GPU sẽ dịch xuống K nhỏ hơn nữa.

**→** Cuối cùng, em xin đối chiếu lại với lý thuyết đã học.

---

## Slide 21 — Đối chiếu lý thuyết OpenMP  *(~1.0')*

*(Lướt bảng, không đọc từng dòng)* Bảng này tóm tắt cách đồ án ánh xạ vào các chủ đề OpenMP.
Song song mức pixel, work-sharing qua `parallel for` và `distribute`, chia sẻ dữ liệu qua
`shared`, `private`, `map`. Đặc biệt là hai dòng em muốn nhấn: **reduction** — dùng cho tổng
theo cụm trên CPU ở V2; và **synchronization bằng atomic** — dùng khi update trên GPU ở V4.
Cuối cùng là target offloading ở V3, V4, và toàn bộ phần phân tích hiệu năng.

Nói cách khác, đồ án không chỉ *dùng* các chỉ thị này, mà còn cho thấy *khi nào chọn cái nào*.

**→** Và đó dẫn em đến kết luận.

---

## Slide 22 — Kết luận  *(~1.3')*

Em xin đọng lại ba điều.

**Một**: về kỹ thuật, đồ án đã vận dụng đầy đủ work-sharing, data sharing, reduction,
synchronization và target offloading — và quan trọng hơn, cho thấy lựa chọn cơ chế phải theo
phần cứng, như chuyện reduction đảo thành atomic khi lên GPU.

**Hai**: hai yếu tố quyết định hiệu năng offload là **giữ dữ liệu thường trú trên GPU** và
**workload phải đủ nặng về tính toán**.

**Ba, và là kết luận trung tâm** *(nói chậm)*: OpenMP GPU offload **không phải lúc nào cũng
nhanh hơn** — nó có lợi khi bài toán chuyển sang compute-bound. Với K-means, đó là khi K đủ
lớn, và ở đó bản V4 của em đạt tới 15,6 lần, vượt cả CPU 28 luồng.

*(Câu kết)* Nói gọn lại: điều em làm được không chỉ là song song hóa một thuật toán — mà là
*xác định được điều kiện để việc song song hóa đó đáng giá, và giải thích được cơ chế đằng sau
điều kiện ấy.*

Em xin cảm ơn thầy/cô và cả lớp đã lắng nghe. Em sẵn sàng nhận câu hỏi.

---

## Ngân hàng câu hỏi phản biện (chuẩn bị sẵn)

- **"Sao không dùng CUDA cho nhanh hơn?"** → "Trọng tâm của đồ án là OpenMP vì tính khả chuyển:
  cùng một mã nguồn chạy được cả CPU lẫn GPU chỉ bằng đổi pragma và compiler. CUDA nhanh hơn
  nhưng khóa cứng vào NVIDIA và nằm ngoài phạm vi môn học."
- **"Vì sao match không phải 100% tuyệt đối ở K=32?"** → "Lệch 0,001% là do thứ tự cộng số thực
  giữa các luồng khác nhau — phép cộng float không có tính kết hợp tuyệt đối. Đây là sai số làm
  tròn, không phải sai thuật toán."
- **"Ảnh nhỏ GPU thua, vậy GPU vô dụng à?"** → "Không ạ. Đó là do overhead cố định lấn át phần
  tính toán ngắn. Chỉ cần tăng workload — K lớn hoặc ảnh lớn — là GPU có lợi ngay, đúng như
  luận điểm chính của em."
- **"Vì sao chỉ đo tới 4096, không đo 8K?"** → "VRAM 16GB thừa sức chứa, nhưng xu hướng đã rõ
  từ 4096. Quan trọng hơn, điểm giao nằm trên trục K, nên em tăng K để có tín hiệu sạch hơn là
  tăng kích thước ảnh."

---

## Bảng canh thời gian (~27 phút — xem gợi ý rút về 25)

| Slide | Nội dung | Phút |
|---|---|---|
| 1–2 | Bìa + Agenda | 1.0 |
| 3–7 | **Phần A** — đặt vấn đề & phân tích | 6.0 |
| 8–14 | **Phần B** — 4 phiên bản (trọng tâm) | 10.6 |
| 15–21 | **Phần C** — thực nghiệm & đánh giá (gồm Slide 19 so sánh CPU/GPU) | 9.4 |
| 22 | Kết luận | 1.3 |
| — | **Tổng** | **~27** |

*Để về đúng ~25 phút:* rút gọn Slide 21 (lý thuyết) còn 2 câu, nói nhanh các slide chuyển mục
(3, 8, 15), ép Slide 20 (thảo luận) còn ~1 phút. *Ba slide phải nói kỹ, đừng vội:* Slide 10
(code V1), Slide 18 (điểm giao K), Slide 19 (so sánh CPU/GPU).
