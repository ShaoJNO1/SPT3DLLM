#!/usr/bin/env python

# Python wrapper for METEOR implementation, by Xinlei Chen
# Acknowledge Michael Denkowski for the generous discussion and help

import os
import hashlib
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

# Assumes meteor-1.5.jar is in the same directory as meteor.py.  Change as needed.
METEOR_JAR = 'meteor-1.5.jar'


# print METEOR_JAR

class Meteor:
    def __init__(self):
        """
        Initializes the Meteor object, starting the Java subprocess with the specified .jar file and arguments.
        """
        # Prefer an explicit override, then the Java executable on PATH.  Do
        # not fall back to a machine-specific absolute path: that made metric
        # evaluation silently non-portable across Linux hosts.
        java_path = os.environ.get('JAVA_BIN') or shutil.which('java')
        if not java_path:
            raise RuntimeError(
                "Java was not found. Install a JRE/JDK or set JAVA_BIN to "
                "the Java executable before running caption evaluation."
            )
        # Some repository copies contain a 133-byte Git LFS pointer instead
        # of the 61 MB paraphrase table. METEOR prints an exception but keeps
        # producing scores in that case. Use only verified COCO 1.5 assets.
        directories = [Path(__file__).resolve().parent]
        try:
            from pycocoevalcap.meteor import meteor as official_meteor
            directories.append(Path(official_meteor.__file__).resolve().parent)
        except ImportError:
            pass
        expected = {
            METEOR_JAR: '1e57b4c72c0830ebe68558f1c799a624e96cbc1b6045c9f6330e26dcff6eafc2',
            'data/paraphrase-en.gz': 'c147ac7d2c91f2fbb3ad31e4b352235061eb83145e0434daf217ee9ca5975f48',
        }
        for directory in directories:
            valid = True
            for name, digest in expected.items():
                path = directory / name
                if not path.is_file():
                    valid = False
                    break
                hasher = hashlib.sha256()
                with path.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        hasher.update(chunk)
                if hasher.hexdigest() != digest:
                    valid = False
                    break
            if valid:
                break
        else:
            raise RuntimeError(
                'METEOR assets are missing, corrupt, or Git LFS pointers. '
                'Install complete assets: python -m pip install --no-deps --force-reinstall pycocoevalcap==1.2'
            )
        self.resource_dir = directory
        self.meteor_cmd = [
            java_path, '-Dfile.encoding=UTF-8', '-Xmx2G', '-jar', str(directory / METEOR_JAR),
            '-', '-', '-stdio', '-l', 'en', '-norm',
        ]

        # Start the subprocess to run METEOR
        # A file prevents an unread stderr pipe from blocking Java. Inspect it
        # before returning scores, including errors from a surviving process.
        self.stderr = tempfile.TemporaryFile()
        self.meteor_p = subprocess.Popen(
            self.meteor_cmd, cwd=str(directory), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.stderr,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )

        # Initialize thread locking for safe concurrent usage
        self.lock = threading.Lock()

    def compute_score(self, gts, res):
        if not gts or gts.keys() != res.keys():
            raise ValueError('METEOR requires nonempty, matching reference/prediction keys.')
        imgIds = gts.keys()
        scores = []

        eval_line = 'EVAL'
        with self.lock:
            try:
                for i in imgIds:
                    if len(res[i]) != 1 or not gts[i]:
                        raise ValueError('METEOR requires one prediction and nonempty references.')
                    stat = self._stat(res[i][0], gts[i])
                    eval_line += ' ||| {}'.format(stat)
                self.meteor_p.stdin.write('{}\n'.format(eval_line).encode())
                self.meteor_p.stdin.flush()
                for i in range(len(imgIds)):
                    scores.append(float(self.meteor_p.stdout.readline().strip()))
                score = float(self.meteor_p.stdout.readline().strip())
                if not all(math.isfinite(value) for value in [score, *scores]):
                    raise ValueError('Java returned non-finite METEOR scores.')
            except (OSError, ValueError) as exc:
                self.stderr.seek(0)
                error = self.stderr.read().decode('utf-8', errors='replace')
                raise RuntimeError(f'METEOR failed: {error or str(exc)}') from exc
            self.stderr.seek(0)
            error = self.stderr.read().decode('utf-8', errors='replace')
            if 'Exception' in error or 'Error' in error:
                raise RuntimeError(f'METEOR reported an error; refusing unreliable scores: {error}')

        return score, scores

    def method(self):
        return "METEOR"

    def _stat(self, hypothesis_str, reference_list):
        # SCORE ||| reference 1 words ||| reference n words ||| hypothesis words
        texts = [' '.join(text.replace('|||', '').split()) for text in [*reference_list, hypothesis_str]]
        score_line = ' ||| '.join(('SCORE', *texts))
        self.meteor_p.stdin.write('{}\n'.format(score_line).encode())
        self.meteor_p.stdin.flush()
        stat = self.meteor_p.stdout.readline().decode().strip()
        if not stat:
            raise ValueError('Java returned no METEOR statistics.')
        return stat

    def _score(self, hypothesis_str, reference_list):
        return self.compute_score({0: reference_list}, {0: [hypothesis_str]})[0]

    def close(self):
        meteor_p = getattr(self, "meteor_p", None)
        try:
            if meteor_p is not None:
                if meteor_p.poll() is None:
                    meteor_p.kill()
                meteor_p.wait(timeout=5)
                for stream in (meteor_p.stdin, meteor_p.stdout):
                    if stream is not None:
                        stream.close()
        except Exception:
            # Ignore cleanup errors during interpreter shutdown.
            pass
        finally:
            stderr = getattr(self, 'stderr', None)
            if stderr is not None:
                stderr.close()

    def __del__(self):
        self.close()
