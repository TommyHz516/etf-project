#!/bin/sh

set -ex
# pythonNow="/data2/research/klocal/bin/python2"
pythonNow="python3"
pythonExe=${pythonNow}
ksimExeNow="/data2/research/ksimrelease/KsimVersion/ksim_latest_py3/ksimrelease/bin/ksim"
ksimExe=${ksimExeNow}
simsumExe="/data2/research/ksimrelease/tools/simsum_v6.py"

rm -rf pnl
rm -rf stage
rm -rf checkpoint
rm -rf alphaKsimBin
rm -rf comboKsimBin
mkdir -p pnl

# export LD_LIBRARY_PATH=./simlib/factornode:$LD_LIBRARY_PATH

simsumExe="/data2/research/ksimrelease/tools/simsum_v6.py"

${pythonExe} setup.py build_ext --inplace

${pythonExe} ${ksimExe} -c ./config.xml

${pythonExe} ${simsumExe} pnl/etf