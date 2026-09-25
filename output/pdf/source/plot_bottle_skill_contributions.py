"""Generate a PGFPlots figure from frozen DTMC absorption probabilities.

Run from any directory with Python 3, then compile the generated .tex with
pdflatex. CSV values are absolute skill-specific absorption probabilities;
bar totals equal system failure probability per execution. Source:
RelAIBotiX/artifacts/final_results_probability_frozen/<experiment>/reliability/reliability.json
"""
import csv
from pathlib import Path
HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE / 'bottle_skill_contributions.csv').open()))
skills = ['Move', 'Pick', 'Carry', 'Place']
y = [7, 6, 4.5, 3.5, 2, 1]
out = [r'''\documentclass[tikz,border=3pt]{standalone}
\usepackage{pgfplots}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\pgfplotsset{compat=1.18}
\definecolor{Move}{HTML}{4C78A8}
\definecolor{Pick}{HTML}{F58518}
\definecolor{Carry}{HTML}{54A24B}
\definecolor{Place}{HTML}{E45756}
\begin{document}
\begin{tikzpicture}[font=\fontsize{8}{9.5}\selectfont]
''']
for panel, cs, title in [(0, 'CS3', '(a) CS3: physical Franka'), (1, 'CS4', '(b) CS4: simulated Franka')]:
 data = [r for r in rows if r['case_study'] == cs]
 labels = [r['policy'].replace('π', r'$\pi$') + r'\enspace ' + r['mass'] for r in data]
 out.append(r'\begin{axis}[' + f'at={{(0,{-panel*164}pt)}},anchor=south west,' + r'''
width=181pt,height=124pt,scale only axis,
xmin=0,xmax=10.4,ymin=0.35,ymax=7.65,
xbar stacked,bar width=9pt,
axis x line*=bottom,axis y line*=left,
y axis line style={draw=none},ytick style={draw=none},
xtick={0,2,4,6,8,10},tick align=outside,
ytick={7,6,4.5,3.5,2,1},
''' + 'yticklabels={' + ','.join('{' + a + '}' for a in labels) + '},\n' + r'''
yticklabel style={font=\fontsize{7}{8}\selectfont},
xticklabel style={font=\fontsize{7}{8}\selectfont},
xmajorgrids=true,grid style={gray!20,line width=0.3pt},
axis line style={black!60,line width=0.4pt},
tick style={black!60,line width=0.4pt},
clip=false,
''' + f'title={{{title}}},title style={{font=\\bfseries\\fontsize{{8}}{{10}}\\selectfont,yshift=3pt}}]\n')
 for skill in skills:
  coords = ' '.join(f'({float(r[skill])/1e-7:.12f},{pos})' for r,pos in zip(data,y))
  out.append(f'\\addplot[fill={skill},draw=white,line width=0.25pt] coordinates {{{coords}}};\n')
 out.append(r"\end{axis}"+"\n")
 out.append(f'\\node[font=\\fontsize{{6.5}}{{8}}\\selectfont] at (90.5pt,{127-panel*164}pt) {{Percentages: shares of each bar\'s total}};\n')
 for r,pos in zip(data,y):
  total=float(r['total'])/1e-7
  out.append(f'\\node[anchor=west,font=\\fontsize{{6.5}}{{8}}\\selectfont,xshift=2pt] at ({total/10.4*181:.8f}pt,{(pos-0.35)/7.3*124-panel*164:.8f}pt) {{$P_{{\\mathrm{{fail}}}} = {total:.2f} \\times 10^{{-7}}$}};\n')
  left = 0.0
  for skill in skills:
   value = float(r[skill])/1e-7
   share = 100*value/total
   narrow = value < 0.72
   style = 'text=white,font=\\bfseries\\fontsize{4.5}{5.5}\\selectfont' if narrow else 'text=white,font=\\bfseries\\fontsize{6}{7}\\selectfont'
   label = f'{share:.0f}\\%'
   if value < 0.45:
    style += f',scale={(value/10.4*181-0.8)/6.7:.4f}'
   out.append(f'\\node[inner sep=0pt,{style}] at ({(left+value/2)/10.4*181:.8f}pt,{(pos-0.35)/7.3*124-panel*164:.8f}pt) {{{label}}};\n')
   left += value


out.append(r'''
\node[align=center,font=\fontsize{6.5}{8}\selectfont] at (60pt,-188pt) {System failure probability per execution, $P_{\mathrm{fail}}$ ($\times 10^{-7}$)};
\node[font=\fontsize{7}{8}\selectfont] at (60pt,-201pt) {Colors: skill-level contributions};
''')
for x,skill in zip([-27,21,66,115],skills):
 out.append(f'\\fill[{skill}] ({x}pt,-216pt) rectangle ++(11pt,6pt);\n')
 out.append(f'\\node[anchor=west] at ({x+14}pt,-213pt) {{{skill}}};\n')
out.append(r'\end{tikzpicture}\end{document}')
(HERE / 'bottle_skill_contributions.tex').write_text(''.join(out).replace('\n\n', '\n'))
print('Generated bottle_skill_contributions.tex')
