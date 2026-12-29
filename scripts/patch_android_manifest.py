"""Patch Flutter-generated Android manifest & Gradle settings for LAN HTTP + gallery video access."""

from __future__ import annotations

from pathlib import Path
import re
import sys


def patch_android_project(mobile_app_dir: Path) -> None:
    manifest_path = mobile_app_dir / "android" / "app" / "src" / "main" / "AndroidManifest.xml"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"AndroidManifest.xml not found at {manifest_path}. "
            "Run `flutter create . --platforms=android` inside mobile_app/ first."
        )

    xml = manifest_path.read_text(encoding="utf-8")

    # 1. Ensure required permissions for LAN FastAPI & video picking exist
    permissions = [
        '<uses-permission android:name="android.permission.INTERNET"/>',
        '<uses-permission android:name="android.permission.ACCESS_NETWORK_STATE"/>',
        '<uses-permission android:name="android.permission.READ_MEDIA_VIDEO"/>',
        '<uses-permission android:name="android.permission.READ_EXTERNAL_STORAGE" android:maxSdkVersion="32"/>',
    ]
    missing = [p for p in permissions if p.split('"')[1] not in xml]
    if missing:
        block = "\n    ".join(missing)
        xml = xml.replace("<application", f"    {block}\n    <application", 1)

    # 2. Allow HTTP cleartext traffic to LAN RTX 3060 server (http://192.168.x.x:8000)
    if 'android:usesCleartextTraffic="true"' not in xml:
        xml = xml.replace("<application", '<application\n        android:usesCleartextTraffic="true"', 1)

    # 3. Set clean Chinese app label
    xml = re.sub(r'android:label="[^"]*"', 'android:label="篮球AI剪辑"', xml, count=1)

    manifest_path.write_text(xml, encoding="utf-8")
    print(f"[android] Patched {manifest_path}")

    # 4. Ensure minSdk >= 21 in build.gradle / build.gradle.kts (required by video_player & image_picker)
    for gname in ("build.gradle", "build.gradle.kts"):
        gpath = mobile_app_dir / "android" / "app" / gname
        if not gpath.is_file():
            continue
        txt = gpath.read_text(encoding="utf-8")
        new_txt = re.sub(r"minSdk\s*=\s*flutter\.minSdkVersion", "minSdk = 21", txt)
        new_txt = re.sub(r"minSdkVersion\s+flutter\.minSdkVersion", "minSdkVersion 21", new_txt)
        if new_txt != txt:
            gpath.write_text(new_txt, encoding="utf-8")
            print(f"[android] Updated minSdk=21 in {gpath}")


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "mobile_app"
    patch_android_project(root)
