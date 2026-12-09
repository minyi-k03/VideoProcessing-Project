# 최종 보고서 docx의 목차·쪽 번호를 Word로 갱신하고 PDF로 내보낸다 (T10.1).
# build_report.py가 만든 docx는 목차 필드가 비어 있으므로 제출 전에 이 스크립트를 한 번 실행한다.
# 사용 (저장소 루트, Windows + Microsoft Word):
#   powershell -ExecutionPolicy Bypass -File report\export_pdf.ps1 -DocxPath "report\out\<파일>.docx"
param([Parameter(Mandatory = $true)][string]$DocxPath)
$docx = (Resolve-Path $DocxPath).Path
$pdf = $docx -replace '\.docx$', '.pdf'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($docx, $false, $false)
    # 내장 목차 스타일(wdStyleTOC1 = -20, wdStyleTOC2 = -21) 간격을 줄인다.
    foreach ($id in -20, -21) {
        $st = $doc.Styles.Item($id)
        $first = ($id -eq -20)
        $st.ParagraphFormat.SpaceBefore = [single]$(if ($first) { 2 } else { 0 })
        $st.ParagraphFormat.SpaceAfter = [single]$(if ($first) { 2 } else { 1 })
        $st.ParagraphFormat.LineSpacingRule = 0  # wdLineSpaceSingle
        $st.Font.Size = [single]$(if ($first) { 10.5 } else { 10 })
        $st.Font.Bold = [int]$(if ($first) { -1 } else { 0 })  # Word의 True = -1
    }
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Save()
    $doc.ExportAsFixedFormat($pdf, 17)  # wdExportFormatPDF
    "pages: " + $doc.ComputeStatistics(2)
    "pdf: " + $pdf
    $doc.Close($false)
} finally {
    $word.Quit()
}
