$ErrorActionPreference = 'Stop'
$data = Import-Csv (Join-Path $PSScriptRoot 'per-matrix.csv')
$summary = @()
$details = @()
foreach ($method in @('scalapack','mgs2','tsqr')) {
    $base = @($data | Where-Object { $_.method -eq $method -and [int]$_.ranks -eq 1 })
    if ($base.Count -ne 30) { throw 'Expected the fixed 30-panel timing subset' }
    foreach ($width in @(0,128,256)) {
        $reference = @($base | Where-Object { $width -eq 0 -or [int]$_.columns -eq $width })
        $t1 = ($reference | ForEach-Object { [double]$_.median_seconds } | Measure-Object -Sum).Sum
        foreach ($p in @(1,2,4,8,16,32)) {
            $rows = @($data | Where-Object { $_.method -eq $method -and [int]$_.ranks -eq $p -and ($width -eq 0 -or [int]$_.columns -eq $width) })
            if ($rows.Count -ne $reference.Count) { throw 'Incomplete strong-scaling series' }
            $logs = @()
            foreach ($row in $rows) {
                $first = @($reference | Where-Object { $_.matrix -eq $row.matrix })
                if ($first.Count -ne 1 -or $first[0].rows -ne $row.rows -or $first[0].columns -ne $row.columns) { throw 'Matrix identity/shape mismatch' }
                if ($row.passed -ne 'True' -or $first[0].passed -ne 'True') { throw 'Failed numerical case cannot enter speedup' }
                $speed = [double]$first[0].median_seconds / [double]$row.median_seconds
                $logs += [Math]::Log($speed)
                if ($width -eq 0) {
                    $details += [pscustomobject]@{
                        method=$method; ranks=$p; matrix=$row.matrix; rows=[int]$row.rows; columns=[int]$row.columns
                        median_seconds=[double]$row.median_seconds; strong_speedup=$speed; efficiency=$speed/$p
                        average_local_height_over_width=[double]$row.rows/($p*[int]$row.columns)
                        conversion_seconds=[double]$row.median_conversion_seconds
                        core_seconds=[double]$row.median_core_seconds
                    }
                }
            }
            $tp = ($rows | ForEach-Object { [double]$_.median_seconds } | Measure-Object -Sum).Sum
            $core = ($rows | ForEach-Object { [double]$_.median_core_seconds } | Measure-Object -Sum).Sum
            $conversion = ($rows | ForEach-Object { [double]$_.median_conversion_seconds } | Measure-Object -Sum).Sum
            $summary += [pscustomobject]@{
                method=$method; ranks=$p; width_group=$(if($width -eq 0){'all'}else{[string]$width}); cases=$rows.Count
                sum_case_medians_seconds=$tp; strong_speedup=$t1/$tp; efficiency=($t1/$tp)/$p
                geometric_mean_per_case_strong_speedup=[Math]::Exp(($logs | Measure-Object -Average).Average)
                sum_case_core_medians_seconds=$core; sum_case_conversion_medians_seconds=$conversion
                conversion_to_total_ratio=$conversion/$tp
            }
        }
    }
}
$summary | Export-Csv (Join-Path $PSScriptRoot 'strong-scaling.csv') -NoTypeInformation
$details | Export-Csv (Join-Path $PSScriptRoot 'strong-scaling-per-matrix.csv') -NoTypeInformation
# Sanity checks on definitions and fixed-input inventory, not performance thresholds.
foreach ($row in $summary) {
    if ($row.ranks -eq 1 -and [Math]::Abs($row.strong_speedup-1) -gt 1e-12) { throw 'Invalid serial reference' }
    if ([Math]::Abs($row.efficiency*$row.ranks-$row.strong_speedup) -gt 1e-12) { throw 'Invalid efficiency' }
}
$summary | Where-Object { $_.width_group -eq 'all' -and $_.ranks -in @(8,16,32) } | ConvertTo-Json
