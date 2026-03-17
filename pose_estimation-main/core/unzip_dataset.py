import zipfile, os, glob

src = 'D:/ur_fall_dataset'
files = sorted(glob.glob(src + '/*.zip'))
total = len(files)

for i, f in enumerate(files, 1):
    name = os.path.splitext(os.path.basename(f))[0]
    out = os.path.join(src, name)
    os.makedirs(out, exist_ok=True)
    print(f'[{i}/{total}] 解压: {os.path.basename(f)}')
    with zipfile.ZipFile(f, 'r') as z:
        z.extractall(out)

print('全部解压完成！')
