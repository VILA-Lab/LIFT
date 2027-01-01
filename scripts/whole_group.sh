set -e
cd "$(dirname "$0")/.."
for dataset in stanford_dogs cub stanford_cars; do
  python run.py --whole_group "$dataset" "$@"
done
