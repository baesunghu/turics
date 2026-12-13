from pathlib import Path
from urllib.request import urlretrieve
import concurrent.futures

out = Path("calibration/images")
out.mkdir(parents=True, exist_ok=True)

# COCO 2017 validation 이미지의 공개 파일명 목록
# 5,000장 중 300장을 사용
base = "http://images.cocodataset.org/val2017/"

# 공식 COCO 검증 이미지 압축 파일에서 파일 목록 확보
import zipfile
import urllib.request

archive = Path("calibration/val2017.zip")

if not archive.exists():
    print("Downloading COCO val2017 archive (~1GB)...")
    urllib.request.urlretrieve(
        "https://images.cocodataset.org/zips/val2017.zip",
        archive
    )

with zipfile.ZipFile(archive) as z:
    names = [
        n for n in z.namelist()
        if n.lower().endswith((".jpg", ".jpeg"))
    ][:300]

    for name in names:
        target = out / Path(name).name
        if not target.exists():
            target.write_bytes(z.read(name))

print(f"Downloaded: {len(names)} images")
