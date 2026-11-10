"""Draw an editable Kinova control diagram.
Install: python -m pip install matplotlib
Run: python draw_kinova.py --dpi 400
Outputs SVG, PDF and PNG beside this script (or use --outdir).
All coordinates, wording and colors are editable below; no Graphviz required.
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

NAVY = '#102849'
BLUE = '#eaf3ff'
TEAL = '#e4f6f2'
AMBER = '#fff2d9'

def draw(outdir, dpi):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(20, 12))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 20), ylim=(0, 12))
    ax.axis('off')
    def text(x,y,s,size=12,weight='normal',ha='center'):
        ax.text(x,y,s,fontsize=size*1.2,fontweight=weight,color=NAVY,
                ha=ha,va='center',linespacing=1.4,zorder=5)
    def panel(x,y,w,h,title,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.2',
                      facecolor=color,edgecolor='#aec3d5',linewidth=1.3,zorder=0))
        text(x+.25,y+h-.4,title,16,'bold','left')
    def box(x,y,w,h,title,body='',color='white',fs=11):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.16',
                      facecolor=color,edgecolor=NAVY,linewidth=1.25,zorder=3))
        if body:
            text(x+w/2,y+h-.3,title,13,'bold')
            text(x+w/2,y+(h-.5)/2,body,fs)
        else:
            text(x+w/2,y+h/2,title,13,'bold')
    def arrow(points,dashed=False):
        xs,ys=zip(*points)
        style=(0,(4,4)) if dashed else '-'
        ax.plot(xs,ys,color=NAVY,lw=1.45 if dashed else 1.8,ls=style,zorder=1)
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
                      mutation_scale=14,color=NAVY,lw=1.45,zorder=2,
                      linestyle=style))
    text(10,11.35,'Kinova task-space control',30,'bold')
    #text(10,10.8,'Shared controller • Hardware or simulation',17)
    panel(.4,4,10.8,5.8,'Shared control loop',BLUE)
    panel(12,7.4,7.6,2.4,'Hardware execution',TEAL)
    panel(12,3.8,7.6,2.6,'Simulation execution',AMBER)
    box(2.8,7.7,2.7,1.15,'Robot model (URDF)','Geometry • Inertia\nJoint limits')
    box(5.9,7.7,2.35,1.15,'Target','Position • Orientation\nSpatial velocity')
    box(8.6,7.7,2.2,1.15,'Controller gains','Kp • Kd\nJoint damping')
    box(.65,4.9,1.85,1.5,'Robot state','Joint position q\nJoint velocity v')
    box(2.95,4.65,2.6,2,'Pinocchio model','Tool pose • Jacobian J\nTool velocity Jv\nGravity g(q)')
    box(6,4.65,2.85,2,'Task-space PD',
        '$F = K_p e + K_d(V_d-Jv)$\n$\\tau = J^T F + g(q)-bv$',fs=12)
    box(9.3,4.8,1.65,1.7,'Torque limits','Joints 1–4\n±39 N·m\nJoints 5–7\n±9 N·m',fs=10)
    arrow([(4.15,7.7),(4.15,6.65)])
    arrow([(7.075,7.7),(7.075,6.65)])
    arrow([(9.7,7.7),(9.7,7.1),(8.1,7.1),(8.1,6.65)])
    arrow([(2.5,5.65),(2.95,5.65)])
    arrow([(5.55,5.65),(6,5.65)])
    arrow([(8.85,5.65),(9.3,5.65)])
    box(12.15,7.7,2.3,1.45,'Command bridge','Map joints\nSend torque')
    box(14.85,7.7,1.9,1.45,'Kinova arm','Low-level\ntorque control')
    box(17.15,7.7,2.3,1.45,'Feedback bridge','Convert to radians\nMap joints',fs=10)
    # text(14.65,9.2,'Kortex cyclic UDP',10)
    arrow([(14.45,8.425),(14.85,8.425)])
    arrow([(16.75,8.425),(17.15,8.425)])
    box(12.4,4.25,2.9,1.35,'Forward dynamics','Compute acceleration\nusing ABA')
    box(16.2,4.25,2.9,1.35,'Limit & integrate','Cap acceleration\nUpdate q, v')
    arrow([(15.3,4.95),(16.2,4.95)])
    arrow([(10.95,5.65),(11.6,5.65),(11.6,8.425),(12.15,8.425)])
    arrow([(11.6,5.65),(11.6,4.95),(12.4,4.95)])
    # text(11.65,6.8,'Execution\nmode',10)
    arrow([(17.65,4.25),(17.65,3.15),(1.85,3.15),(1.85,4.9)])
    text(9.5,3.38,'Simulated q, v',12,'bold')
    arrow([(18.3,7.7),(18.3,7.05),(19.55,7.05),(19.55,2.45),(1.2,2.45),(1.2,4.9)])
    text(9.5,2.68,'Measured q, v',12,'bold')
    box(6.7,.55,7.1,1.05,'Visualization & recording','Robot motion • Targets • Errors • Torques',BLUE)
    arrow([(4.25,4.65),(4.25,1.05),(6.7,1.05)],True)
    arrow([(19.45,8.425),(19.8,8.425),(19.8,.85),(13.8,.85)],True)
    arrow([(19.1,4.95),(19.65,4.95),(19.65,1.3),(13.8,1.3)],True)
    text(.6,1.25,'Solid: control and state\nDashed: monitoring',11,ha='left')
    outdir.mkdir(parents=True,exist_ok=True)
    for ext in ('svg','pdf','png'):
        path=outdir/f'kinova_control.{ext}'
        fig.savefig(path,dpi=dpi,facecolor='white')
        print(path.resolve())
    plt.close(fig)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dpi',type=int,default=300,help='PNG resolution; vector exports stay sharp at any zoom')
    parser.add_argument('--outdir',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    draw(args.outdir,args.dpi)
