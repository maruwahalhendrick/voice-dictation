#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_DIR="${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}"
BUILD_TOOLS="$SDK_DIR/build-tools/35.0.0"
PLATFORM_JAR="$SDK_DIR/platforms/android-35/android.jar"

BUILD_DIR="$ROOT_DIR/build"
DIST_DIR="$ROOT_DIR/dist"
KEYSTORE="$ROOT_DIR/voice-dictate-release.keystore"
APK_OUT="$DIST_DIR/VoiceDictate-v1.0.apk"

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR/res_compiled" "$BUILD_DIR/gen" "$BUILD_DIR/classes" "$BUILD_DIR/dex" "$DIST_DIR"

echo "[1/7] Compiling resources (aapt2)..."
"$BUILD_TOOLS/aapt2" compile --dir "$ROOT_DIR/res" -o "$BUILD_DIR/res_compiled/resources.zip"

echo "[2/7] Linking resources & generating R.java..."
"$BUILD_TOOLS/aapt2" link \
  -I "$PLATFORM_JAR" \
  --manifest "$ROOT_DIR/AndroidManifest.xml" \
  --java "$BUILD_DIR/gen" \
  --min-sdk-version 24 \
  --target-sdk-version 35 \
  -o "$BUILD_DIR/unaligned.apk" \
  "$BUILD_DIR/res_compiled/resources.zip"

echo "[3/7] Compiling Java sources (javac --release 11)..."
javac --release 11 \
  -cp "$PLATFORM_JAR" \
  -d "$BUILD_DIR/classes" \
  "$BUILD_DIR/gen/com/marwhal/voicedictate/R.java" \
  "$ROOT_DIR/src/com/marwhal/voicedictate/"*.java

echo "[4/7] Converting bytecode to DEX (d8 --min-api 24)..."
"$BUILD_TOOLS/d8" \
  --release \
  --min-api 24 \
  --lib "$PLATFORM_JAR" \
  --output "$BUILD_DIR/dex" \
  "$BUILD_DIR/classes/com/marwhal/voicedictate/"*.class

echo "[5/7] Packaging classes.dex into APK..."
(cd "$BUILD_DIR/dex" && zip -q -u "$BUILD_DIR/unaligned.apk" classes.dex)

echo "[6/7] Aligning APK (zipalign)..."
"$BUILD_TOOLS/zipalign" -f -p 4 "$BUILD_DIR/unaligned.apk" "$BUILD_DIR/aligned.apk"

if [[ ! -f "$KEYSTORE" ]]; then
  echo "[*] Generating persistent signing keystore..."
  keytool -genkeypair -v \
    -keystore "$KEYSTORE" \
    -alias voicedictate \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -storepass voicedictate123 -keypass voicedictate123 \
    -dname "CN=Maruwahal Hendrick, OU=Personal, O=VoiceDictate, L=Sukabumi, ST=West Java, C=ID" >/dev/null 2>&1
fi

echo "[7/7] Signing & verifying APK (apksigner)..."
"$BUILD_TOOLS/apksigner" sign \
  --ks "$KEYSTORE" \
  --ks-key-alias voicedictate \
  --ks-pass pass:voicedictate123 \
  --key-pass pass:voicedictate123 \
  --out "$APK_OUT" \
  "$BUILD_DIR/aligned.apk"

"$BUILD_TOOLS/apksigner" verify --verbose "$APK_OUT"
ls -lh "$APK_OUT"
