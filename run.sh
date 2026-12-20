#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out="$root/results"
input=
channel=6
upload=0

die() { printf 'YOLO: %s\n' "$*" >&2; exit 1; }
usage() { echo "bash run.sh [图片或目录] [--output 目录] [--upload] [--channel 1-6]"; }
while (($#)); do
    case "$1" in
        --upload) upload=1 ;;
        --channel) [[ ${2:-} =~ ^[1-6]$ ]] || die "通道须为 1 到 6"; channel=$2; shift ;;
        --output) [[ -n ${2:-} ]] || die "缺少输出目录"; out=$2; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) die "未知参数: $1" ;;
        *) [[ -z $input ]] || die "只接受一个输入路径"; input=$1 ;;
    esac
    shift
done
input=${input:-"$root/examples"}
[[ -e $input ]] || die "找不到输入: $input"
engine_dir="$root/engine"
(cd "$engine_dir" && sha256sum -c SHA256SUMS) || die "请核对 engine/ 下的 v11 引擎"
read -r _ engine < "$engine_dir/SHA256SUMS"

export PATH="/usr/local/cuda/bin:$PATH"
build="$root/build"
if [[ ! -f "$build/CMakeCache.txt" ]]; then
    cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release
fi
cmake --build "$build" -j2
mkdir -p -- "$out"
out=$(cd -- "$out" && pwd)
exec 8<"$out"
flock -n 8 || die "输出目录正被使用: $out"
args=("$engine_dir/$engine" "$input" "$out")
if ((upload)); then
    list=$(mktemp "$build/jpegs.XXXXXXXX")
    trap 'rm -f -- "$list"' EXIT
    args+=("$list")
fi
"$build/yolo" "${args[@]}"
((upload)) || exit 0

# 网关配置由 uploader 读取并校验；本脚本只交付已落盘的 JPEG 和通道。
uploader=${GW_UPLOADER:-"$root/tools/upload_image.py"}
if [[ -z ${GW_UPLOADER:-} && ! -f $uploader ]]; then
    uploader="$root/../02_remote_upgrade/upload_image.py"
fi
[[ -f $uploader ]] || die "未找到上传脚本，请设置 GW_UPLOADER；结果保留在 $out"
while IFS= read -r -d '' jpeg; do
    python3 "$uploader" "$jpeg" --channel "$channel" </dev/null ||
        die "上传失败: $jpeg；结果保留在 $out"
done < "$list"
