# 本地 RTX 4060 (8GB VRAM) 启动校准版 14B GGUF + 内置 Web 聊天界面（约占 6.3 GB 显存，实测 12.8 tok/s）
$srv = ".\local_runtime\llama_cuda\llama-server.exe"
$gguf = ".\outputs\jiangnan_v2_14b_calibrated_L052_Q4_K_M.gguf"
& $srv -m $gguf -ngl 34 -c 4096 -fa on --cache-type-k q8_0 --cache-type-v q8_0 --host 127.0.0.1 --port 8080
