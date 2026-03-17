import urllib.request
import os

# 下载目录，保存到D盘
save_dir = r"D:/ur_fall_dataset"
os.makedirs(save_dir, exist_ok=True)

base_url = "http://fenix.ur.edu.pl/~mkepski/ds/data/"

# 跌倒序列 fall-01 到 fall-30
fall_files = [f"fall-{str(i).zfill(2)}-cam0-rgb.zip" for i in range(1, 31)]

# 日常动作序列 adl-01 到 adl-40
adl_files = [f"adl-{str(i).zfill(2)}-cam0-rgb.zip" for i in range(1, 41)]

all_files = fall_files + adl_files

def show_progress(count, block_size, total_size):
    if total_size > 0:
        percent = count * block_size * 100 // total_size
        print(f"\r  进度: {min(percent, 100)}%", end="", flush=True)

total = len(all_files)
for idx, filename in enumerate(all_files, 1):
    save_path = os.path.join(save_dir, filename)
    if os.path.exists(save_path):
        print(f"[{idx}/{total}] 已存在，跳过: {filename}")
        continue
    url = base_url + filename
    print(f"[{idx}/{total}] 下载: {filename}")
    try:
        urllib.request.urlretrieve(url, save_path, reporthook=show_progress)
        print(f"\r  完成: {filename}")
    except Exception as e:
        print(f"\r  失败: {filename} — {e}")

print("\n全部下载完成！")
