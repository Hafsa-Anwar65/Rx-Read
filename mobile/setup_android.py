"""Patch the Android project that `flutter create` generates, so scheduled
notifications, links and text-to-speech work. Safe to run more than once.

    cd mobile
    flutter create --project-name rxread --org com.rxread --platforms android .
    python setup_android.py
"""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent / "android" / "app"
MANIFEST = ROOT / "src" / "main" / "AndroidManifest.xml"

PERMISSIONS = [
    "android.permission.INTERNET",
    "android.permission.POST_NOTIFICATIONS",
    "android.permission.RECEIVE_BOOT_COMPLETED",
    "android.permission.VIBRATE",
]

RECEIVERS = """
        <receiver android:exported="false" android:name="com.dexterous.flutterlocalnotifications.ScheduledNotificationReceiver" />
        <receiver android:exported="false" android:name="com.dexterous.flutterlocalnotifications.ScheduledNotificationBootReceiver">
            <intent-filter>
                <action android:name="android.intent.action.BOOT_COMPLETED"/>
                <action android:name="android.intent.action.MY_PACKAGE_REPLACED"/>
                <action android:name="android.intent.action.QUICKBOOT_POWERON" />
                <action android:name="com.htc.intent.action.QUICKBOOT_POWERON"/>
            </intent-filter>
        </receiver>
"""

QUERY_INTENTS = """
        <intent>
            <action android:name="android.intent.action.VIEW" />
            <data android:scheme="https" />
        </intent>
        <intent>
            <action android:name="android.intent.action.TTS_SERVICE" />
        </intent>
"""


def patch_manifest() -> None:
    xml = MANIFEST.read_text(encoding="utf-8")

    missing = [p for p in PERMISSIONS if p not in xml]
    if missing:
        lines = "".join(f'    <uses-permission android:name="{p}" />\n' for p in missing)
        xml = re.sub(r"(\s*<application)", "\n" + lines.rstrip("\n") + r"\1", xml, count=1)

    if "ScheduledNotificationReceiver" not in xml:
        xml = xml.replace("</application>", RECEIVERS.lstrip("\n") + "    </application>", 1)

    if "android.intent.action.TTS_SERVICE" not in xml:
        if "<queries>" in xml:
            xml = xml.replace("<queries>", "<queries>" + QUERY_INTENTS.rstrip(), 1)
        else:
            xml = xml.replace("</manifest>", "    <queries>" + QUERY_INTENTS + "    </queries>\n</manifest>", 1)

    MANIFEST.write_text(xml, encoding="utf-8")
    print("patched", MANIFEST)


def patch_gradle() -> None:
    kts = ROOT / "build.gradle.kts"
    groovy = ROOT / "build.gradle"
    if kts.exists():
        path, flag, dep = kts, "isCoreLibraryDesugaringEnabled = true", 'coreLibraryDesugaring("com.android.tools:desugar_jdk_libs:2.1.4")'
    elif groovy.exists():
        path, flag, dep = groovy, "coreLibraryDesugaringEnabled true", "coreLibraryDesugaring 'com.android.tools:desugar_jdk_libs:2.1.4'"
    else:
        sys.exit("No android/app/build.gradle(.kts) found. Run `flutter create` first.")

    text = path.read_text(encoding="utf-8")
    if flag not in text:
        if "compileOptions {" in text:
            text = text.replace("compileOptions {", "compileOptions {\n        " + flag, 1)
        else:
            text = text.replace("android {", "android {\n    compileOptions {\n        " + flag + "\n    }", 1)
    if "desugar_jdk_libs" not in text:
        if re.search(r"^dependencies \{", text, re.MULTILINE):
            text = re.sub(r"^dependencies \{", "dependencies {\n    " + dep, text, count=1, flags=re.MULTILINE)
        else:
            text += "\ndependencies {\n    " + dep + "\n}\n"
    path.write_text(text, encoding="utf-8")
    print("patched", path)


if __name__ == "__main__":
    if not MANIFEST.exists():
        sys.exit("android/ folder not found. Run `flutter create --platforms android .` inside mobile/ first.")
    patch_manifest()
    patch_gradle()
    print("Done. Now run: flutter pub get && flutter run")
