import pandas as pd
import pytest
from ml.swing_duration.train import partitions, eligible, recent_candles, recent_frame, BARS_PER_DAY

def frame(n=1000):
    return pd.DataFrame({'bar_index':range(n),'label_end':range(n),'duration_features_ready':True,'pivot_duration_ready':True})

def test_purge():
    p=partitions(frame(),9)
    assert len(p['train'])==491
    assert p['train'].bar_index.max()+9<p['validation'].bar_index.min()
    assert p['selection'].bar_index.max()+9<p['test'].bar_index.min()

def test_invalid_timeline():
    with pytest.raises(ValueError): partitions(frame().drop(index=10),9)

def test_small_partition():
    with pytest.raises(ValueError): partitions(frame(100),213)

def test_invalid_label():
    f=frame(); f.loc[0,'label_end']=100
    with pytest.raises(ValueError): partitions(f,9)

def test_eligible():
    f=frame(); f.loc[0,'duration_features_ready']=False
    assert len(eligible(f,'pivot'))==999

def test_recent_candles_keeps_tail_window():
    n=100*BARS_PER_DAY
    candles=pd.DataFrame({'open_time_ms':[i*900_000 for i in range(n)]})
    out=recent_candles(candles,90)
    assert len(out)==90*BARS_PER_DAY

def test_recent_frame_keeps_tail_rows():
    f=frame(90*BARS_PER_DAY+50)
    out=recent_frame(f,90)
    assert len(out)==90*BARS_PER_DAY
    assert out.bar_index.iloc[0]==50
