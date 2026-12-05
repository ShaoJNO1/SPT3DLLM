// Transcribed from Tables 1 and 2 of the supplied V33 manuscript.
// Null means not reported; no scores are inferred or interpolated.
window.SPT_RESULTS = {
  qaRows: [
    {method:'LL3DA', backbone:'OPT-1.3B', stage:'', qa:[13.53,76.79,15.88,37.31], sqa:null},
    {method:'PerLA', backbone:'OPT-1.3B', stage:'', qa:[14.49,78.13,17.44,39.60], sqa:null},
    {method:'3D-LLaVA', backbone:'Vicuna-1.5-7B', stage:'', qa:[17.10,92.60,18.40,43.10], sqa:54.50},
    {method:'Fase3D', backbone:'Qwen2.5-3B', stage:'G→S', qa:[17.12,90.11,18.24,42.56], sqa:53.90},
    {method:'Fase3D', backbone:'Vicuna-1.5-7B', stage:'G→S', qa:[16.87,91.74,18.61,43.37], sqa:54.30},
    {method:'SPT3D-LLM', backbone:'Qwen2.5-3B', stage:'Generalist', qa:[16.58,85.83,17.66,42.28], sqa:49.87},
    {method:'SPT3D-LLM', backbone:'Qwen2.5-3B', stage:'G→S', qa:[17.55,91.08,18.83,43.62], sqa:53.42},
    {method:'SPT3D-LLM', backbone:'Qwen3-8B', stage:'Generalist', qa:[16.86,88.78,17.92,43.20], sqa:51.26},
    {method:'SPT3D-LLM', backbone:'Qwen3-8B', stage:'G→S', qa:[18.11,94.14,19.05,44.07], sqa:54.88}
  ],
  captionRows: [
    {method:'LL3DA', backbone:'OPT-1.3B', stage:'', scanrefer:[36.79,65.19,55.06,25.97], nr3d:[28.75,51.18,56.61,25.91]},
    {method:'PerLA', backbone:'OPT-1.3B', stage:'', scanrefer:[38.02,69.41,56.80,29.07], nr3d:[31.24,55.06,59.13,28.52]},
    {method:'3D-LLaVA', backbone:'Vicuna-1.5-7B', stage:'', scanrefer:[36.90,78.80,57.70,27.10], nr3d:[null,null,null,null]},
    {method:'Fase3D', backbone:'Qwen2.5-3B', stage:'', scanrefer:[41.34,78.14,57.63,27.92], nr3d:[30.24,54.91,57.14,26.48]},
    {method:'SPT3D-LLM', backbone:'Qwen2.5-3B', stage:'Generalist', scanrefer:[41.43,69.82,58.55,26.93], nr3d:[29.61,50.72,58.29,26.93]},
    {method:'SPT3D-LLM', backbone:'Qwen2.5-3B', stage:'G→S', scanrefer:[44.38,75.26,62.41,29.47], nr3d:[31.98,54.31,60.85,29.14]},
    {method:'SPT3D-LLM', backbone:'Qwen3-8B', stage:'Generalist', scanrefer:[43.79,73.24,61.68,27.59], nr3d:[30.84,53.46,60.09,27.88]},
    {method:'SPT3D-LLM', backbone:'Qwen3-8B', stage:'G→S', scanrefer:[46.02,79.18,65.37,30.08], nr3d:[33.25,57.81,62.32,30.23]}
  ]
};
