$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
$data = Get-Content (Join-Path $PSScriptRoot 'analysis.json') -Raw | ConvertFrom-Json
$strong = Import-Csv (Join-Path $PSScriptRoot 'strong-scaling.csv') | Where-Object { $_.width_group -eq 'all' }
$folder = Join-Path $PSScriptRoot 'figures'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$palette = @{scalapack='#555555';mgs2='#245B86';tsqr='#C5652D'}
foreach ($kind in @('runtime','speedup','strong-scaling','efficiency')) {
    $chart = New-Object System.Windows.Forms.DataVisualization.Charting.Chart
    $chart.Width=1500; $chart.Height=900; $chart.BackColor=[System.Drawing.Color]::White
    $area=New-Object System.Windows.Forms.DataVisualization.Charting.ChartArea 'main'
    $area.AxisX.Title='MPI ranks (one numerical thread per rank)'
    $area.AxisY.Title=switch($kind){'runtime'{'Sum of panel medians (seconds)'} 'speedup'{'Speedup vs ScaLAPACK (geometric mean)'} 'strong-scaling'{'Strong-scaling speedup: T(1) / T(p)'} 'efficiency'{'Parallel efficiency: T(1) / [p T(p)] (%)'}}
    $area.AxisY.Minimum=0; $area.AxisX.Interval=1; $area.AxisX.MajorGrid.Enabled=$false
    $area.AxisY.MajorGrid.LineColor=[System.Drawing.Color]::LightGray
    foreach ($axis in @($area.AxisX,$area.AxisY)) {
        $axis.LabelStyle.Font=New-Object System.Drawing.Font('Arial',14)
        $axis.TitleFont=New-Object System.Drawing.Font('Arial',16)
    }
    $chart.ChartAreas.Add($area)
    $title=$chart.Titles.Add($(switch($kind){'runtime'{'Standalone QR: runtime scaling'} 'speedup'{'Standalone QR: complete-runtime speedup'} 'strong-scaling'{'Standalone QR: fixed-input strong scaling'} 'efficiency'{'Standalone QR: strong-scaling efficiency'}}))
    $title.Font=New-Object System.Drawing.Font('Arial',22,[System.Drawing.FontStyle]::Bold)
    $subtitle=$chart.Titles.Add('30 captured panels; explicit Q + replicated R; layout conversion included; median of 5 repeats')
    $subtitle.Font=New-Object System.Drawing.Font('Arial',13)
    if ($kind -in @('strong-scaling','efficiency')) {
        $definition=$chart.Titles.Add('T(p) = sum of 30 panel median times at p ranks; each method uses its own T(1); single node')
        $definition.Font=New-Object System.Drawing.Font('Arial',12)
    }
    $caption=$chart.Titles.Add('Source: analysis.json | HPC2 cn12069, job 2116606 | 13 Nov 2026 | One allocation; descriptive samples')
    $caption.Docking='Bottom';$caption.Font=New-Object System.Drawing.Font('Arial',11)
    $legend=New-Object System.Windows.Forms.DataVisualization.Charting.Legend
    $legend.Docking='Bottom';$legend.Font=New-Object System.Drawing.Font('Arial',14);$chart.Legends.Add($legend)
    foreach ($method in @('scalapack','mgs2','tsqr')) {
        $series=New-Object System.Windows.Forms.DataVisualization.Charting.Series $method
        $series.ChartType='Line';$series.BorderWidth=3;$series.MarkerStyle='Circle';$series.MarkerSize=8
        $series.Color=[System.Drawing.ColorTranslator]::FromHtml($palette[$method])
        $series.IsXValueIndexed=$true
        $source=if($kind -in @('strong-scaling','efficiency')){$strong}else{$data.scaling}
        foreach ($row in ($source | Where-Object {$_.method -eq $method} | Sort-Object {[int]$_.ranks})) {
            $value=switch($kind){'runtime'{$row.sum_case_medians_seconds} 'speedup'{$row.geometric_mean_speedup} 'strong-scaling'{$row.strong_speedup} 'efficiency'{100*[double]$row.efficiency}}
            if($null -eq $value){continue}
            $index=$series.Points.AddXY([double]$row.ranks,[double]$value)
            $series.Points[$index].AxisLabel=[string]$row.ranks
        }
        $chart.Series.Add($series)
    }
    if($kind -eq 'strong-scaling') {
        $ideal=New-Object System.Windows.Forms.DataVisualization.Charting.Series 'ideal'
        $ideal.ChartType='Line';$ideal.BorderWidth=2;$ideal.BorderDashStyle='Dash';$ideal.Color=[System.Drawing.Color]::DarkGray;$ideal.IsXValueIndexed=$true
        foreach($p in @(1,2,4,8,16,32)){$i=$ideal.Points.AddXY([double]$p,[double]$p);$ideal.Points[$i].AxisLabel=[string]$p}
        $chart.Series.Add($ideal)
    }
    $chart.SaveImage((Join-Path $folder ($kind+'.png')),[System.Windows.Forms.DataVisualization.Charting.ChartImageFormat]::Png)
    $chart.Dispose()
}
