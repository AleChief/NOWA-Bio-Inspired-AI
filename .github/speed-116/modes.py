import sys,io,json,contextlib,collections; from pathlib import Path
root,seed,minutes=sys.argv[1:4]; sys.path.insert(0,sys.argv[4])
import bench_issue_112_colony as colony
M=collections.Counter(); U=[0.0,0.0]; A=colony.apply_cortex_settings
def install(s):
    import decision_arbitrator as d
    f=d.DecisionArbitrator.arbitrate
    def spy(self,**k):
        o=f(self,**k); M[o['decision_mode']]+=1; U[0]=max(U[0],float(o['global_uncertainty'])); U[1]=max(U[1],float(o['normalized_td_variance'])); return o
    d.DecisionArbitrator.arbitrate=spy
    return A(s)
colony.apply_cortex_settings=install
with contextlib.redirect_stdout(io.StringIO()): colony.main(['--root',root,'--seed',seed,'--minutes',minutes])
print('minutes',minutes,'seed',seed,dict(M),'max uncertainty',U[0],'max normalized td variance',U[1])
