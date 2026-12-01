#!/bin/sh
# Print the Homebrew formula for Skywrite release <version>,
# pinning each archive's SHA-256 from that release's SHA256SUMS:
#   packaging/homebrew/formula.sh 1.0.0 SHA256SUMS > skywrite.rb
# The release workflow attaches the result to the GitHub release and pushes
# it to FlyCockpit/homebrew-tap as Formula/skywrite.rb.
set -eu

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <version> <checksums-file>" >&2
  exit 2
fi

version=$1
sums=$2

case "$version" in
  ""|*[!0-9A-Za-z.+-]*)
    echo "formula.sh: invalid version: $version" >&2
    exit 1
    ;;
esac

if ! printf '%s\n' "$version" | grep -Eq '^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-((0|[1-9][0-9]*)|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(\.((0|[1-9][0-9]*)|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$'; then
  echo "formula.sh: invalid version: $version" >&2
  exit 1
fi

if [ ! -r "$sums" ]; then
  echo "formula.sh: unreadable checksums file: $sums" >&2
  exit 1
fi

sum() {
  file="skywrite-$version-$1.tar.gz"
  hash=$(awk -v f="$file" '
    NF == 2 && ($2 == f || $2 == "*" f) && length($1) == 64 && $1 ~ /^[0-9a-fA-F]+$/ {
      if (found) { dup = 1; exit 1 }
      h = tolower($1)
      found = 1
    }
    END {
      if (dup || !found) exit 1
      print h
    }
  ' "$sums") || {
    echo "formula.sh: missing, invalid, or duplicate SHA-256 for $file" >&2
    exit 1
  }
  printf '%s\n' "$hash"
}

base="https://github.com/FlyCockpit/skywrite/releases/download/v$version"
# Looked up first, so a missing, invalid, or duplicate entry stops the script (set -e).
mac_arm=$(sum aarch64-apple-darwin)
mac_intel=$(sum x86_64-apple-darwin)
linux_arm=$(sum aarch64-unknown-linux-musl)
linux_intel=$(sum x86_64-unknown-linux-musl)

cat <<RUBY
class Skywrite < Formula
  desc "Agent-friendly media understanding, synchronization, and editing CLI"
  homepage "https://github.com/FlyCockpit/skywrite"
  version "$version"
  license "MIT"

  on_macos do
    on_arm do
      url "$base/skywrite-$version-aarch64-apple-darwin.tar.gz"
      sha256 "$mac_arm"
    end
    on_intel do
      url "$base/skywrite-$version-x86_64-apple-darwin.tar.gz"
      sha256 "$mac_intel"
    end
  end

  on_linux do
    on_arm do
      url "$base/skywrite-$version-aarch64-unknown-linux-musl.tar.gz"
      sha256 "$linux_arm"
    end
    on_intel do
      url "$base/skywrite-$version-x86_64-unknown-linux-musl.tar.gz"
      sha256 "$linux_intel"
    end
  end
RUBY
cat <<'RUBY'

  depends_on "ffmpeg"

  def install
    bin.install "skywrite"
    doc.install "THIRD_PARTY_LICENSES.html",
                "fonts-OFL.txt",
                "transcribe-cpp-THIRD-PARTY-LICENSES.md"
    doc.install "musl-COPYRIGHT.txt" if File.exist?("musl-COPYRIGHT.txt")
  end

  def caveats
    <<~EOS
      Verify your FFmpeg setup with:
        skywrite doctor

      Homebrew's ffmpeg formula omits libass (burned-in captions) and
      rubberband (pitch-preserving speed changes). For those features,
      install ffmpeg-full and put it first on your PATH:
        brew install ffmpeg-full
        export PATH="$(brew --prefix ffmpeg-full)/bin:$PATH"
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/skywrite --version")
  end
end
RUBY
