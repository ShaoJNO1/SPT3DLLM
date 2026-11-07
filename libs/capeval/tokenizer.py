"""COCO/ScanQA PTB tokenization, with JAVA_BIN and checked subprocess output."""
import os
from pathlib import Path
import shutil
import subprocess


def ptb_tokenize(captions):
    # Reuse the official JAR and punctuation list, not a regex approximation.
    try:
        from pycocoevalcap.tokenizer import ptbtokenizer
    except ImportError as exc:
        raise RuntimeError('Install evaluation assets: python -m pip install --no-deps pycocoevalcap==1.2') from exc
    java = os.environ.get('JAVA_BIN') or shutil.which('java')
    if not java:
        raise RuntimeError('Java was not found. Set JAVA_BIN to the Java executable.')
    jar = Path(ptbtokenizer.__file__).with_name(ptbtokenizer.STANFORD_CORENLP_3_4_1_JAR)
    if not jar.is_file():
        raise RuntimeError(f'Missing PTB tokenizer JAR: {jar}; reinstall pycocoevalcap==1.2.')
    keys = [key for key, values in captions.items() for _ in values]
    if not keys:
        return {key: [] for key in captions}
    sentences = '\n'.join(text.replace('\r', ' ').replace('\n', ' ')
                          for values in captions.values() for text in values)
    result = subprocess.run(
        [java, '-Dfile.encoding=UTF-8', '-cp', str(jar),
         'edu.stanford.nlp.process.PTBTokenizer', '-preserveLines', '-lowerCase'],
        input=sentences + '\n', text=True, encoding='utf-8', capture_output=True,
        timeout=120, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'PTB tokenization failed: {result.stderr.strip()}')
    # Preserve empty answers, including the last one; never drop/reorder samples.
    lines = result.stdout.split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    if len(lines) != len(keys):
        raise RuntimeError(f'PTB returned {len(lines)} lines for {len(keys)} captions.')
    tokenized = {key: [] for key in captions}
    for key, line in zip(keys, lines):
        tokenized[key].append(' '.join(word for word in line.rstrip().split(' ')
                                       if word not in ptbtokenizer.PUNCTUATIONS))
    return tokenized
