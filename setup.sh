source ~/miniconda3/etc/profile.d/conda.sh

conda clean --all -y
pip cache purge

conda create -n lt python=3.12 -y

conda activate lt
pip install -r requirements.txt
