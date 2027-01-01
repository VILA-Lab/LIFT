set -e
cd "$(dirname "$0")/.."
for request in requests/*.json; do
  python run.py --request "$request" "$@"
done
