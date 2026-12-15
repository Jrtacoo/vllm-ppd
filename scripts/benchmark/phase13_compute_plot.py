#!/usr/bin/env python3
"""Draw Phase13 E2 vector figures from verified analysis tables (stdlib only)."""
import argparse
import csv
from html import escape
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'artifacts/phase13-experiment2-compute/analysis'
OUT=ROOT/'results/figures/phase13/experiment2-compute/original-compute'
CASES=[('decode_only','Decode','#4E79A7'),('append_prefill','Append','#2A9D8F'),
       ('full_chunk_1','Full · chunk 1','#E58B35'),('full_chunk_2','Full · chunk 2','#BA76A6')]

def load(name):
    with (DATA/name).open(newline='') as f:return list(csv.DictReader(f))

def esc(value):return escape(str(value),quote=True)

def rect(x,y,w,h,fill,rx=0,stroke='none',sw=0):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(0,w):.2f}" height="{h:.2f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'

def line(x1,y1,x2,y2,color='#E4EAF0',width=1,dash=''):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>'

def txt(x,y,s,size=15,color='#263548',weight='400',anchor='start'):
    return f'<text x="{x}" y="{y}" font-family="Inter,Arial,sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{esc(s)}</text>'

def svg_start(w,h,title,subtitle):
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">',
      rect(0,0,w,h,'#F5F8FB'),rect(28,26,w-56,h-52,'#FFFFFF',18),
      txt(60,73,title,25,'#16283D','700'),txt(60,101,subtitle,13,'#5F7185')]
    return parts

def plot_efficiency(rows,forwards):
    w,h=1220,656
    p=svg_start(w,h,'BF16 Tensor compute in selected forwards',
      'NCU arithmetic counts + matched Phase11 normal execution times  |  3 captures per condition')
    p += [rect(60,124,536,443,'#F8FAFD',13),rect(624,124,536,443,'#F8FAFD',13)]
    lookup={(int(r['batch']),r['case']):r for r in rows}
    samples={(int(r['batch']),r['case']):[x for x in forwards if int(x['batch'])==int(r['batch']) and x['case']==r['case']] for r in rows}
    for batch,left in ((10,60),(250,624)):
        p.append(txt(left+22,158,f'BACKGROUND BATCH = {batch}',15,'#263548','700'))
        chart_x=left+26; chart_w=480; bar_y=203; scale=480/65
        for tick in (0,20,40,60):
            x=chart_x+tick*scale
            p += [line(x,181,x,525,'#DCE5EC',1,'3 4'),txt(x,549,f'{tick}%',12,'#718295',anchor='middle')]
        for j,(case,label,color) in enumerate(CASES):
            r=lookup[(batch,case)]
            y=bar_y+j*83
            value=float(r['tensor_efficiency_pct_median'])
            p += [txt(chart_x,y,label,15,'#25384C','600'),
                  rect(chart_x,y+12,480,15,'#E8EDF2',7),
                  rect(chart_x,y+12,value*scale,15,color,7),
                  txt(chart_x+480,y+5,f'{value:.1f}%',16,color,'700','end')]
            for x in samples[(batch,case)]:
                v=float(x['tensor_efficiency_pct'])
                p.append(f'<circle cx="{chart_x+v*scale:.2f}" cy="{y+19.5:.2f}" r="3" fill="#FFFFFF" stroke="#1C3145" stroke-width="1.1"/>')
            tf=float(r['bf16_tensor_tflops_normal_median'])
            p.append(txt(chart_x,y+46,f'{tf:.1f} TFLOP/s during BF16 Tensor kernels',12,'#728195'))
    p += [line(60,588,1160,588),
      txt(60,614,'Efficiency = ideal BF16 Tensor time / measured Tensor-kernel time.',12,'#63758A'),
      txt(60,634,'NCU sustained BF16 reference: ~290 TFLOP/s median. Dots show the three matched repeats.',12,'#63758A'),'</svg>']
    (OUT/'bf16-compute-efficiency.svg').write_text('\n'.join(p)+'\n')

def plot_bound(forwards):
    w,h=1220,700
    p=svg_start(w,h,'Optimistic compute-only time bound',
      'Replace measured BF16 Tensor-kernel time with NCU sustained peak; hold other work and gaps fixed')
    colors=[('#2A9D8F','Ideal BF16 compute'),('#F5B85B','Potential saving'),
            ('#8C7BC3','Other kernels'),('#91A4B8','Kernel gaps / outside body')]
    x=60
    for color,label in colors:
        p += [rect(x,122,15,15,color,3),txt(x+22,135,label,13,'#526579')]
        x += 245 if label!='Kernel gaps / outside body' else 0
    by={(int(r['batch']),r['case']):[] for r in forwards}
    for r in forwards:by[(int(r['batch']),r['case'])].append(r)
    for batch,left,axis in ((10,60,220),(250,624,260)):
        p.append(rect(left,160,536,461,'#F8FAFD',13))
        p.append(txt(left+22,192,f'BACKGROUND BATCH = {batch}',15,'#263548','700'))
        x0=left+25; width=470
        for tick in range(0,axis+1,50):
            xpos=x0+tick/axis*width
            p += [line(xpos,214,xpos,575,'#DCE5EC',1,'3 4'),
                  txt(xpos,602,f'{tick}',12,'#718295',anchor='middle')]
        for j,(case,label,_) in enumerate(CASES):
            records=by[(batch,case)]
            selected=sorted(records,key=lambda r:float(r['execute_ms']))[1]
            y=232+j*87
            values=[float(selected['ideal_tensor_ms']),float(selected['upper_saving_ms']),
                    float(selected['other_kernel_ms']),
                    float(selected['body_gap_ms'])+float(selected['outside_body_ms'])]
            total=float(selected['execute_ms'])
            assert abs(sum(values)-total)<.01,(batch,case,values,total)
            p += [txt(x0,y,label,15,'#25384C','600'),
                  txt(x0+width,y,f'{total:.1f} ms  ·  ≤{float(selected["upper_speedup"]):.2f}×',13,'#526579','600','end')]
            start=x0
            for value,(color,_) in zip(values,colors):
                seg=value/axis*width
                p.append(rect(start,y+12,seg,23,color,4 if start==x0 else 0))
                start += seg
    p += [line(60,645,1160,645),
          txt(60,671,'Upper bound assumes all unused BF16 Tensor capacity can be filled; memory and launch constraints may prevent this.',12,'#63758A'),'</svg>']
    (OUT/'compute-time-upper-bound.svg').write_text('\n'.join(p)+'\n')


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    OUT=parser.parse_args().output_dir
    OUT.mkdir(parents=True,exist_ok=True)
    rows=load('condition-summary.csv')
    forwards=load('forward-summary.csv')
    plot_efficiency(rows,forwards)
    plot_bound(forwards)
    print('\n'.join(str(p) for p in OUT.glob('*.svg')))

if __name__=='__main__':main()
