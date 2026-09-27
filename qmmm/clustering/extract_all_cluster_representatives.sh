#!/usr/bin/env bash
set -euo pipefail

# Extract the central ("middle") frame recorded for every existing GROMOS
# cluster. This script does not rerun clustering and does not overwrite the
# original representative_frame.pdb files.

for cluster_log in rep{1,2,3}/{WT,G153V,S254M}/cluster.log; do
    system_dir=$(dirname "$cluster_log")
    trajectory="$system_dir/reduced_output_aligned.xtc"
    topology="$system_dir/step6.0_minimization.tpr"
    output_dir="$system_dir/all_cluster_representatives"

    if [[ ! -f "$trajectory" || ! -f "$topology" ]]; then
        echo "Missing trajectory or topology in $system_dir" >&2
        exit 1
    fi

    mkdir -p "$output_dir"

    while IFS='|' read -r cluster_field size_field middle_field _; do
        read -r cluster_number <<< "$cluster_field"
        read -r cluster_size _ <<< "$size_field"
        read -r middle_time_ps _ <<< "$middle_field"

        # cluster.log times are in ps; names are reported in ns for clarity.
        middle_time_ns=$(awk -v time_ps="$middle_time_ps" 'BEGIN {printf "%.0f", time_ps / 1000.0}')
        output_pdb="$output_dir/cluster_${cluster_number}_middle_${middle_time_ns}ns.pdb"

        if [[ -e "$output_pdb" ]]; then
            echo "Keeping existing: $output_pdb"
            continue
        fi

        echo "Extracting $system_dir cluster $cluster_number ($cluster_size frames) at ${middle_time_ns} ns"
        printf '0\n' | gmx trjconv \
            -s "$topology" \
            -f "$trajectory" \
            -dump "$middle_time_ps" \
            -o "$output_pdb"
    done < <(grep -E '^\s+[0-9]+\s+\|' "$cluster_log")
done
