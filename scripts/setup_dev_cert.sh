#!/usr/bin/env bash
set -euo pipefail

# Create and trust a local self-signed Code Signing certificate ("MixedInput Dev") in the login keychain,
# matching the "Murmur Dev" pattern so local rebuilds preserve TCC/Accessibility grants and signing identity.
#
# Usage: bash scripts/setup_dev_cert.sh

CERT_NAME="${MIXEDINPUT_CODESIGN_IDENTITY:-MixedInput Dev}"
KEYCHAIN="${HOME}/Library/Keychains/login.keychain-db"

if security find-identity -v -p codesigning 2>/dev/null | grep -Fq "\"${CERT_NAME}\""; then
  echo "OK: Code signing identity \"${CERT_NAME}\" already exists and is valid:"
  security find-identity -v -p codesigning | grep -F "\"${CERT_NAME}\""
  exit 0
fi

TMP_DIR="$(mktemp -d /tmp/mixedinput-cert.XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

cat > "${TMP_DIR}/cert.cfg" <<EOF
[req]
distinguished_name = req_distinguished_name
x509_extensions = v3_codesign
prompt = no

[req_distinguished_name]
CN = ${CERT_NAME}

[v3_codesign]
keyUsage = critical, digitalSignature
extendedKeyUsage = codeSigning
basicConstraints = critical, CA:false
EOF

echo "=== [1/3] 生成 10 年自签名代码签名证书 (${CERT_NAME}) ==="
openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout "${TMP_DIR}/key.pem" \
  -out "${TMP_DIR}/cert.pem" \
  -days 3650 \
  -config "${TMP_DIR}/cert.cfg" 2>/dev/null

# Use legacy-compatible PKCS#12 encryption so macOS Security.framework imports cleanly across OpenSSL 3.x.
P12_PASS="mixedinput-local-dev"
openssl pkcs12 -export \
  -legacy \
  -inkey "${TMP_DIR}/key.pem" \
  -in "${TMP_DIR}/cert.pem" \
  -out "${TMP_DIR}/cert.p12" \
  -passout "pass:${P12_PASS}" 2>/dev/null || \
openssl pkcs12 -export \
  -inkey "${TMP_DIR}/key.pem" \
  -in "${TMP_DIR}/cert.pem" \
  -out "${TMP_DIR}/cert.p12" \
  -passout "pass:${P12_PASS}"

echo "=== [2/3] 导入私钥与证书至登录钥匙串 ==="
security import "${TMP_DIR}/cert.p12" \
  -k "${KEYCHAIN}" \
  -P "${P12_PASS}" \
  -T /usr/bin/codesign \
  -T /usr/bin/security

echo "=== [3/3] 信任证书用于代码签名（如弹出系统认证框，请按指纹或输入密码） ==="
security add-trusted-cert -p codeSign -k "${KEYCHAIN}" "${TMP_DIR}/cert.pem"

echo ""
echo "=== 验证结果 ==="
security find-identity -v -p codesigning | grep -F "\"${CERT_NAME}\""
