"""Generate the distributable Colab notebook without requiring nbformat."""
import json
from pathlib import Path

def md(text):
    return dict(cell_type='markdown', metadata={}, source=text.splitlines(keepends=True))

def code(text):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=text.splitlines(keepends=True))

cells = [
    md('# C1 TinyStories — воспроизведение на Colab GPU\n\nВыберите **Среда выполнения → Сменить среду выполнения → T4 GPU**, затем выполняйте ячейки по порядку. Нужен архив `c1_colab_source.zip` из комплекта. Данные и результаты находятся во временном хранилище Colab: скачайте архивы до отключения сессии.\n'),
    code("from google.colab import files\nuploaded = files.upload()  # выберите c1_colab_source.zip\nassert 'c1_colab_source.zip' in uploaded\n"),
    code("import os, zipfile, pathlib\nroot = pathlib.Path('/content/c1')\nif root.exists():\n    import shutil\n    shutil.rmtree(root)\nroot.mkdir(exist_ok=True)\nwith zipfile.ZipFile('/content/c1_colab_source.zip') as z:\n    z.extractall(root)\nos.chdir(root)\n!python -m pip -q install -r requirements-colab.txt\n"),
    code("import torch, platform, subprocess, sys\nprint('Python', platform.python_version(), 'Torch', torch.__version__)\nassert torch.cuda.is_available(), 'Выберите GPU в настройках среды выполнения'\nprint('GPU:', torch.cuda.get_device_name(0))\nsubprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=open('pip-freeze.txt','w'), check=True)\n"),
    md('## Основная сетка\n18 последовательных запусков, каждый по 2000 шагов. Ячейка завершится только после всей серии. Для нового повторения используйте пустой каталог результатов: скрипт не перезаписывает существующие запуски.\n'),
    code("import itertools, subprocess, sys\nwith open('batch_run.log', 'w', buffering=1) as log:\n    for w, l, s in itertools.product((64,256),(1,4,8),(1,2,3)):\n        print('START',w,l,s, flush=True)\n        log.write(f'START {w} {l} {s}\\n')\n        cmd=[sys.executable,'-u','-m','scripts.c1_experiment','--width',str(w),'--layers',str(l),'--seed',str(s),'--steps','2000','--eval-every','200','--eval-batches','30','--batch-size','8','--seq-len','128','--train-stories','50000','--val-stories','2000','--test-stories','2000','--generation-prompts','50','--generation-tokens','64','--data','/content/c1/main_data','--output','/content/c1/main_results']\n        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)\n        log.write(f'FINISHED {w} {l} {s}\\n')\n    log.write('ALL COMPLETE\\n')\nprint('18 runs complete')\n"),
    code("!python -m scripts.c1_analyze --runs /content/c1/main_results --out /content/c1/analysis\n"),
    md('## Выгрузка\nПервый архив содержит таблицы, логи и генерации; второй — все checkpoint-файлы и может быть большим.\n'),
    code("import zipfile\nfrom google.colab import files\nwith zipfile.ZipFile('/content/c1_results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:\n    for folder in ('main_results','analysis'):\n        for p in (root/folder).rglob('*'):\n            if p.is_file() and p.name != 'checkpoint.pt': z.write(p,p.relative_to(root))\n    for name in ('batch_run.log','pip-freeze.txt'):\n        z.write(root/name,name)\nfiles.download('/content/c1_results.zip')\n"),
    code("with zipfile.ZipFile('/content/c1_checkpoints.zip','w',compression=zipfile.ZIP_STORED) as z:\n    for p in (root/'main_results').glob('*/checkpoint.pt'):\n        z.write(p,p.relative_to(root))\nfiles.download('/content/c1_checkpoints.zip')\n"),
]
notebook = dict(cells=cells, metadata={'colab': {'provenance': []}, 'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'}}, nbformat=4, nbformat_minor=5)
out = Path('notebooks/c1_gpu_reproduction.ipynb')
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
print(out)

