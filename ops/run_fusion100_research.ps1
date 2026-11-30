$ErrorActionPreference = 'Stop'
Set-Location D:\RETECO
$env:HF_HUB_OFFLINE='1'
$env:PYTHONUTF8='1'
$env:TOKENIZERS_PARALLELISM='false'
$domains = @('bitcoin','cardano','economics','genealogy','history','hsm','iota','law','monero','politics','quant','travel','workplace')
foreach ($mode in @('title','full')) {
 foreach ($objective in @('ce','fusion')) {
  $tag = "fusion100_${mode}_${objective}_s17_20261115"
  $params = @('scripts/train_ce_fusion.py','--model','models/bge-reranker-v2-m3','--domains') + $domains + @('--groups-prefix','results/fusion100_groups','--tag',$tag,'--epochs','2','--lr','1.5e-5','--freeze-layers','8','--window-mode','max','--max-windows','3','--max-len','508','--q-cap','256','--q-cap-words','0','--q-mode',$mode,'--pool-chunk','4','--val-depth','100','--val-qids','results/fusion100_split.json','--grad-accum','4','--fusion-select','--loss','ndcg','--val-metric','domain_macro','--dump-val-scores')
  if ($objective -eq 'fusion') { $params += '--fusion-train' }
  $ErrorActionPreference = 'Continue'
  & D:\anaconda\python.exe @params *> "logs\$tag.log"
  $trainExitCode = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  if ($trainExitCode -ne 0) { throw "Experiment failed: $tag; see logs" }
 }
}
