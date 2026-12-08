# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: motminhtoi (MSSV: 2A202603746) · Máy: Intel x86_64, 15.7 GB RAM, NVIDIA GeForce RTX 2050 4 GB (Vulkan) · Engine + phiên bản: llama.cpp b13070 (llama-server)
Model: Qwen3-1.7B (--tier 8gb, nhỏ hơn Qwen3-8B của đề) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (`llama.cpp b13070`, Vulkan trên NVIDIA GeForce RTX 2050) với **`Qwen3-1.7B-Q8_0.gguf`**, **`-np 1`**, và bố cục prompt **A** (đặt khối system + 18 tool cố định ở đầu). Dưới SLO (`TTFT p95 ≤ 2 s`, `ITL ≤ 100 ms`), `-np 1` đạt knee **1.0 req/s** (`goodput max = 0.956 req/s`, `ITL p50 = 22 ms`), cao hơn hẳn `-np 2` (`0.35 req/s`) và `-np 4` (`0.5 req/s` theo TTFT nhưng đã vỡ SLO ITL), và **`Qwen3-1.7B-Q8_0` đã qua gate** (trong khi `Q4_K_M` trượt gate ở Cửa 1).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q8_0.gguf | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 1.0 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức cho standard attention (GQA) của Qwen3: `bytes/token = 2 × layers × kv_heads × head_dim × bytes_per_element` (với `f16` là 2 byte/element, `q8_0` là 34/32 byte/element).
- `Qwen3-0.6B` và `Qwen3-1.7B` (28 layers, 8 kv_heads, 128 head_dim): **114.688 B/token** (112 KiB/token), ở `-c 4096` tốn **448,0 MiB**.
- `Qwen3-4B` và `Qwen3-8B` (36 layers, 8 kv_heads, 128 head_dim): **147.456 B/token** (144 KiB/token), ở `-c 4096` tốn **576,0 MiB**.
- `Qwen3-14B` (40 layers, 8 kv_heads, 128 head_dim): **163.840 B/token** (160 KiB/token), ở `-c 4096` tốn **640,0 MiB**.

Đối chiếu với `llama-server` (`Qwen3-1.7B-Q4_K_M.gguf`, `-c 4096`, `-np 1`):
- `f16`: tính **448,00 MiB**, server cấp phát **448,0 MiB** → lệch **+0,00 %**.
- `q8_0` (bật `-fa on`): tính **238,00 MiB**, server cấp phát **238,0 MiB** → lệch **+0,00 %**.

Công thức khớp hoàn toàn (0 %) vì Qwen3 dùng GQA chuẩn trên toàn bộ layer, không có sliding window hay hybrid/MLA.

## 2 · Thứ tự prompt

Dự đoán trước khi đo: Layout B (đặt giờ thay đổi lên đầu prompt) sẽ chậm hơn Layout A (đặt khối system + 18 tool cố định ở đầu) nhiều lần do mất prefix cache ở mỗi lượt; còn `--cache-reuse 256` có thể giúp B khớp lại phần khối cố định phía sau.

Kết quả đo 20 lượt (`-np 1`):
- **A (`--cache-reuse 0`)**: TTFT trung vị **62 ms**, `cache_n` **2.990**, `prompt_n` **42** (tái sử dụng toàn bộ khối system + tool cố định, chỉ prefill phần câu hỏi cuối).
- **B (`--cache-reuse 0`)**: TTFT trung vị **1.852 ms**, `cache_n` **14**, `prompt_n` **3.018** (chậm hơn A ~30 lần).
- **B (`--cache-reuse 256`)**: TTFT trung vị **1.805 ms**, `cache_n` **14**, `prompt_n` **3.018**.

Kết luận: Dự đoán đúng ở nửa đầu (B chậm hơn A rất nhiều do mất prefix cache), nhưng **sai ở nửa sau** — `--cache-reuse 256` **không** cứu được B (`cache_n` vẫn là 14). Lý do là trong `llama-server`, vòng `--cache-reuse` chỉ bỏ qua token dư trong cache (khi cắt bớt lịch sử) chứ không bỏ qua token mới bị đổi trong prompt, nên một token giờ thay đổi ở đầu prompt đã chặn toàn bộ phần khớp phía sau.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): `max_mean_kld <= 0,05`, `min_same_top_pct >= 90 %`, `max_vi_drop_pts <= 5` điểm % (lý do: Trợ lý Vận hành LogiX-VN cần gọi tool và trả lời tiếng Việt chính xác nên cần giữ độ lệch phân phối và sai số ở mức thấp).

| Bản | GiB | tg128 (t/s) | pp512 (t/s) | mean KLD | top-1 % | VN /30 | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-1.7B-Q4_K_M | 1.03 | 83.3 ± 0.3 | 1995 ± 6.7 | 0.2193 | 74.4 | 6/30 (20.0%) | Trượt |
| Qwen3-1.7B-Q8_0 | 1.71 | 54.2 ± 0.0 | 2340 | 0.0000 | 100.0 | 5/30 (16.7%) | Qua |

Nhận xét:
- **Pha decode vs prefill:** Quant xuống `Q4_K_M` tăng tốc **decode (`tg128`) ~54 %** (`54,2 → 83,3 t/s`) do decode bị giới hạn bởi băng thông bộ nhớ, nhưng **không tăng tốc prefill (`pp512`)** (`1.995` vs `2.340 t/s` — prefill bị giới hạn bởi năng lực tính toán).
- **Kết quả gate:** Chỉ **`Qwen3-1.7B-Q8_0` qua gate** (làm base chuẩn cho KLD). `Q4_K_M` trượt ở Cửa 1 (`mean KLD = 0,2193 > 0,05` và `top-1 = 74,4 % < 90 %`), dù điểm tiếng Việt nhỉnh hơn 1 câu (`6/30` vs `5/30`, chênh ±1 câu không có ý nghĩa thống kê trên 30 câu).

![Quant ladder](../results/quant.svg)

## 4 · Knee

Dự đoán trước khi đo (`Qwen3-1.7B-Q8_0`): `-np 2` hoặc `-np 4` sẽ cho knee cao hơn `-np 1`, nhưng khi tăng lên `-np 4` thì ITL mỗi request sẽ tăng do chia sẻ năng lực tính của GPU RTX 2050 (4 GB VRAM).

Kết quả open-loop Poisson (20 request mỗi mức rate `0.2–1.25 req/s`, cùng seed, prefix đã warm-up trong cache của mọi slot):
- **`-np 1`**: **knee = 1.0 req/s** (`p95 TTFT = 1,78 s ≤ 2 s`, `ITL p50 = 22 ms`), `goodput max = 0,956 req/s`. Ở `1.25 req/s`, `p95 TTFT` vượt SLO lên `2,06 s`.
- **`-np 2`**: **knee = 0.35 req/s** (`p95 TTFT = 1,84 s ≤ 2 s`, `ITL p50 = 46 ms`), `goodput max = 0,714 req/s`; khi tải nhẹ `ITL p50 = 38 ms` (tăng gần gấp đôi so với `-np 1`).
- **`-np 4`**: `knee_rate` theo TTFT là **0.5 req/s** (`p95 TTFT = 1,58 s ≤ 2 s`), nhưng **ITL p50 đã vọt lên `90–139 ms`** (từ `0.35 req/s` trở đi `ITL p50 = 106–155 ms` đã **vỡ ngưỡng ITL ≤ 100 ms**), nên `goodput max` chỉ còn **`0,152 req/s`**.

Kết luận: Dự đoán ban đầu (`-np 2` hoặc `-np 4` thắng) là **sai**. Ngay cả khi 1 request chạy một mình, thời gian hoàn thành đã tăng từ `0,75 s` (`-np 1`) lên `1,29 s` (`-np 2`) và `2,06 s` (`-np 4`): thêm slot trên GPU RTX 2050 (4 GB VRAM) không tăng thông lượng mà làm mỗi bước decode chậm đi mạnh (do tranh chấp băng thông VRAM và tràn KV cache `-c 16384` ở `-np 4` sang RAM hệ thống). Vì vậy `-np 1` là cấu hình tối ưu nhất đạt cả SLO TTFT lẫn ITL.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề:** Đo trên `Qwen3-1.7B` (`--tier 8gb`) thay vì `Qwen3-8B` để phù hợp với laptop 15,7 GB RAM / 4 GB VRAM; với `8B`, thời gian phục vụ sẽ lâu hơn và knee sẽ thấp hơn.
- **Base logits cho KLD:** Do dùng `--tier 8gb` không tải bản BF16, KLD trong Task 3 dùng `Qwen3-1.7B-Q8_0.gguf` làm `--base-model` (nên `Q8_0` mặc nhiên có KLD = 0 và top-1 = 100%).
- **Phần cứng & VRAM:** GPU RTX 2050 chỉ có 4 GB VRAM, nên khi chạy `-np 4` (`-c 16384`) tổng model + KV cache tiệm cận/tràn VRAM khiến tốc độ tụt mạnh.
- **Cỡ mẫu & phạm vi:** Sweep chỉ dùng 20 request/rate; Cửa 2 (needle-in-a-haystack context dài) chưa đo; 30 task tiếng Việt chạy greedy với `n_predict=32` chỉ đạt `5–6/30` (nhiều câu bị cắt trước khi ra đáp án cuối hoặc model nhỏ suy luận sai).
