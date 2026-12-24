# Kaggle job: unpack the project bundle and run all GPU experiments for Paper 1.
import glob, os, shutil, subprocess, zipfile
PROJ = "/kaggle/working/proj"
os.makedirs(PROJ, exist_ok=True)
srcs = glob.glob("/kaggle/input/**/src/evaluate.py", recursive=True)
if srcs:
    root = srcs[0].rsplit("/src/", 1)[0]
    shutil.copytree(root, PROJ, dirs_exist_ok=True)
else:
    z = glob.glob("/kaggle/input/**/bundle.zip", recursive=True)[0]
    zipfile.ZipFile(z).extractall(PROJ)
print(os.listdir(PROJ), flush=True)
subprocess.run("nvidia-smi", shell=True)
with open("/kaggle/working/run.log", "w") as log:
    p = subprocess.Popen(["bash", f"{PROJ}/kaggle/run3.sh"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line); log.flush()
    p.wait()
shutil.make_archive("/kaggle/working/results", "zip", f"{PROJ}/results")
