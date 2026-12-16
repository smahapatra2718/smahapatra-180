"""Regenerate the demonstration plot from the included trajectory samples."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).parent
t, left, right = np.loadtxt(root/'opening.csv', delimiter=',', skiprows=1).T
fig, ax = plt.subplots(figsize=(3.42,1.32), layout='constrained')
ax.axvspan(4,5.1,color='#e9eaf1')
for y,c,label in [(left,'#008eb4','Left'),(right,'#ce236b','Right')]:
    ax.plot(t,100*y,lw=1.25,color=c,label=label)
ax.set(xlim=(0,t[-1]),ylim=(0,43),xticks=range(0,14,2),yticks=[0,20,40])
ax.set_xlabel('Time (s)',fontsize=8,labelpad=1)
ax.set_ylabel('Opening (%)',fontsize=8,labelpad=2)
ax.spines[['top','right']].set_visible(False)
ax.tick_params(labelsize=7,length=2,pad=2)
ax.legend(frameon=False,fontsize=7,ncol=2,loc='upper right',borderpad=0)
fig.savefig(root/'figures/opening.pdf')
