"""Three-screen Tkinter desktop interface: Configure, Live Monitor, Results."""
from __future__ import annotations
import os, sys, subprocess, threading, time, webbrowser, json, shutil
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import psutil
from PIL import Image, ImageTk
ROOT=Path(__file__).resolve().parent

class ProjectGUI(tk.Tk):
    def __init__(self):
        super().__init__(); self.title('Distributed Processing Lab | Comparison Studio v2.0'); self.geometry('1440x940'); self.minsize(1120,760)
        self.proc=None; self.dashboard_url=None; self.started_at=None; self.monitor_job=None; self.last_progress=(0,1)
        self.data_file=tk.StringVar(value=''); self.problem=tk.StringVar(value='Graph Processing'); self.algorithm=tk.StringVar(value='BFS')
        self.mode=tk.StringVar(value='multicore'); self.size=tk.StringVar(value='10000')
        self.workers=tk.StringVar(value='2'); self.chunk=tk.StringVar(value='1000'); self.scheduling=tk.StringVar(value='dynamic')
        self.repeats=tk.StringVar(value='3'); self.seed=tk.StringVar(value='42'); self.k=tk.StringVar(value='4')
        self.advanced_operation=tk.StringVar(value='All operations')
        self.advanced_tasks=tk.StringVar(value='24'); self.advanced_workload=tk.StringVar(value='30000')
        self.advanced_chunk=tk.StringVar(value='4'); self.advanced_repeats=tk.StringVar(value='3')
        self.advanced_workers=tk.StringVar(value='2'); self.advanced_scheduling=tk.StringVar(value='both')
        self.status=tk.StringVar(value='Ready'); self.cpu=tk.StringVar(value='CPU: --'); self.ram=tk.StringVar(value='RAM: --')
        self.elapsed=tk.StringVar(value='Elapsed: 0.0 s'); self.worker_state=tk.StringVar(value='Child processes (incl. scheduler/nanny): 0'); self.current_mode=tk.StringVar(value='Mode: --'); self.completed=tk.StringVar(value='Completed tasks: 0'); self.failed=tk.StringVar(value='Failed tasks: 0')
        self._build(); self.after(500,self._monitor_tick)

    def _build(self):
        style=ttk.Style(self)
        try: style.theme_use('clam')
        except tk.TclError: pass
        self.configure(bg='#0b1220')
        style.configure('TFrame',background='#111c2e')
        style.configure('TLabel',background='#111c2e',foreground='#e6edf7',font=('Segoe UI',10))
        style.configure('Title.TLabel',font=('Segoe UI',20,'bold'),foreground='#ffffff')
        style.configure('Sub.TLabel',foreground='#9fb2c9')
        style.configure('TButton',font=('Segoe UI',9,'bold'),padding=9,background='#203b5b',foreground='#f4f8ff')
        style.map('TButton',background=[('active','#2b5b86'),('disabled','#253246')],foreground=[('disabled','#8296b1')])
        style.configure('Accent.TButton',font=('Segoe UI',10,'bold'),padding=11,background='#1677b8',foreground='white')
        style.map('Accent.TButton',background=[('active','#2295dc')])
        style.configure('TNotebook',background='#111c2e',borderwidth=0)
        style.configure('TNotebook.Tab',padding=(16,9),font=('Segoe UI',9,'bold'))
        style.map('TNotebook.Tab',background=[('selected','#24547b')],foreground=[('selected','#ffffff')])
        style.configure('TLabelframe',background='#111c2e',foreground='#e6edf7')
        style.configure('TLabelframe.Label',background='#111c2e',foreground='#69b7ff',font=('Segoe UI',10,'bold'))
        style.configure('Treeview',background='#0b1626',foreground='#e6edf7',fieldbackground='#0b1626',rowheight=26)
        style.configure('Treeview.Heading',background='#1c2d45',foreground='#ffffff',font=('Segoe UI',9,'bold'))
        style.map('Treeview',background=[('selected','#245b8f')])

        shell=ttk.Frame(self); shell.pack(fill='both',expand=True)
        self.sidebar=tk.Frame(shell,bg='#0b1220',width=220); self.sidebar.pack(side='left',fill='y'); self.sidebar.pack_propagate(False)
        brand=tk.Frame(self.sidebar,bg='#0b1220'); brand.pack(fill='x',padx=18,pady=(24,28))
        tk.Label(brand,text='DPL',bg='#0b1220',fg='#67c2ff',font=('Segoe UI',29,'bold')).pack(anchor='w')
        tk.Label(brand,text='DISTRIBUTED LAB',bg='#0b1220',fg='white',font=('Segoe UI',10,'bold')).pack(anchor='w')
        tk.Label(brand,text='Experiment workspace',bg='#0b1220',fg='#8296b1',font=('Segoe UI',9)).pack(anchor='w',pady=(3,0))
        tk.Frame(self.sidebar,bg='#25344a',height=1).pack(fill='x',padx=14,pady=(0,16))
        self.nav_buttons={}
        for key,label in [('configure','⚙  Configure & Run'),('advanced','✦  Advanced Lab'),('monitor','◉  Live Monitor'),('results','▥  Results & Charts')]:
            b=tk.Button(self.sidebar,text=label,anchor='w',relief='flat',bd=0,bg='#0b1220',fg='#c7d4e5',activebackground='#1b3552',activeforeground='white',font=('Segoe UI',10,'bold'),padx=18,pady=13,command=lambda k=key:self.show_screen(k))
            b.pack(fill='x',padx=8,pady=3); self.nav_buttons[key]=b
        tk.Frame(self.sidebar,bg='#25344a',height=1).pack(fill='x',padx=14,pady=(18,12))
        tk.Label(self.sidebar,text='DASK DASHBOARD',bg='#0b1220',fg='#8296b1',font=('Segoe UI',8,'bold')).pack(anchor='w',padx=18)
        self.dashboard_state=tk.StringVar(value='Not running')
        tk.Label(self.sidebar,textvariable=self.dashboard_state,bg='#0b1220',fg='#f0c674',font=('Segoe UI',9),wraplength=180,justify='left').pack(anchor='w',padx=18,pady=(5,8))
        tk.Button(self.sidebar,text='Open Dashboard ↗',command=self.open_dashboard,relief='flat',bg='#173b5e',fg='white',activebackground='#245b8f',padx=12,pady=8).pack(fill='x',padx=14)
        self.main_area=ttk.Frame(shell); self.main_area.pack(side='left',fill='both',expand=True)
        header=ttk.Frame(self.main_area,padding=(22,16)); header.pack(fill='x')
        ttk.Label(header,text='DISTRIBUTED PROCESSING LAB  •  COMPARISON STUDIO',style='Title.TLabel').pack(anchor='w')
        ttk.Label(header,text='Configure experiments  /  monitor execution  /  analyze performance',style='Sub.TLabel').pack(anchor='w',pady=(3,0))
        self.pages={}
        self.configure_tab=ttk.Frame(self.main_area,padding=(20,8)); self.advanced_tab=ttk.Frame(self.main_area,padding=(20,8)); self.monitor_tab=ttk.Frame(self.main_area,padding=(20,8)); self.results_tab=ttk.Frame(self.main_area,padding=(20,8))
        self.pages={'configure':self.configure_tab,'advanced':self.advanced_tab,'monitor':self.monitor_tab,'results':self.results_tab}
        self._build_config(); self._build_advanced(); self._build_monitor(); self._build_results()
        footer=ttk.Frame(self.main_area,padding=(20,8)); footer.pack(fill='x',side='bottom')
        ttk.Label(footer,textvariable=self.status,style='Sub.TLabel').pack(side='left')
        ttk.Button(footer,text='Stop Current Run',command=self.stop_process).pack(side='right')
        self.show_screen('configure')

    def show_screen(self,key):
        for page in self.pages.values(): page.pack_forget()
        self.pages[key].pack(fill='both',expand=True)
        for name,button in self.nav_buttons.items():
            button.configure(bg='#173b5e' if name==key else '#0b1220',fg='white' if name==key else '#c7d4e5')
        if key=='results': self.refresh_results()
        if key=='advanced': self.refresh_advanced_charts()

    def open_dashboard(self):
        url=getattr(self,'dashboard_url',None)
        if not self.proc or self.proc.poll() is not None or not url:
            messagebox.showinfo('Dask Dashboard', 'No active Dask dashboard was detected. Choose Execution mode = dask and start an experiment.\n\nThe dashboard link is cleared as soon as that Dask cluster stops. Saved charts remain available inside Results & Charts.')
            return
        webbrowser.open(url)
        self._log(f'\n[Opening active Dask dashboard: {url}]\n')

    def _build_config(self):
        box=ttk.LabelFrame(self.configure_tab,text='Experiment configuration',padding=18); box.pack(fill='x',anchor='n')
        fields=[('Problem',self.problem,['K-Means','Graph Processing','Portfolio Monte Carlo']),('Graph model',self.algorithm,['BFS','Shortest Path','PageRank','Degree Centrality']),('Execution mode',self.mode,['sequential','multicore','dask']),('Dataset / simulations / nodes',self.size,['10000','100000','1000000','10000000']),('Workers',self.workers,['1','2','4','8']),('Chunk size',self.chunk,['100','1000','10000','50000','100000']),('Scheduling',self.scheduling,['static','dynamic']),('Repetitions',self.repeats,['1','3','5']),('Random seed',self.seed,None),('K (K-Means) / graph degree',self.k,['2','3','4','5','8'])]
        self.algorithm_label_widget = None
        self.algorithm_widget = None
        self.k_label_widget = None
        self.k_widget = None
        for i,(label,var,values) in enumerate(fields):
            r,c=divmod(i,2)
            label_widget=ttk.Label(box,text=label)
            label_widget.grid(row=r,column=c*2,sticky='w',padx=(8,5),pady=9)
            widget=ttk.Combobox(box,textvariable=var,values=values,state='readonly' if values else 'normal',width=24)
            widget.grid(row=r,column=c*2+1,sticky='ew',padx=(0,20),pady=9)
            if label == 'Graph model':
                self.algorithm_label_widget, self.algorithm_widget = label_widget, widget
            if label.startswith('K (K-Means)'):
                self.k_label_widget, self.k_widget = label_widget, widget
        box.columnconfigure(1,weight=1); box.columnconfigure(3,weight=1)
        self.problem.trace_add('write', lambda *_: self._update_problem_fields())
        self._update_problem_fields()
        data_box=ttk.LabelFrame(self.configure_tab,text='Dataset input (optional)',padding=10); data_box.pack(fill='x',pady=8)
        ttk.Entry(data_box,textvariable=self.data_file).pack(side='left',fill='x',expand=True,padx=5)
        ttk.Button(data_box,text='Browse CSV / JSON',command=self.browse_data).pack(side='left',padx=5)
        ttk.Button(data_box,text='Clear',command=lambda:self.data_file.set('')).pack(side='left',padx=5)
        ttk.Label(self.configure_tab,text='Use numeric CSV for K-Means, edge-list CSV (source,target) or adjacency JSON for Graph, and a CSV with at least three numeric asset-return columns for Portfolio Monte Carlo. Leave blank to generate synthetic data.',style='Sub.TLabel',wraplength=1000).pack(anchor='w',pady=8)
        actions=ttk.LabelFrame(self.configure_tab,text='Actions',padding=14); actions.pack(fill='x',pady=8)
        ttk.Button(actions,text='Run Selected Experiment (one mode)',style='Accent.TButton',command=self.run_selected).grid(row=0,column=0,padx=5,pady=5,sticky='ew')
        ttk.Button(actions,text='Compare ALL 3 Modes',style='Accent.TButton',command=self.run_compare_all).grid(row=0,column=1,padx=5,pady=5,sticky='ew')
        ttk.Button(actions,text='Run Full Graph Benchmark',command=self.run_graph_full).grid(row=0,column=2,padx=5,pady=5,sticky='ew')
        ttk.Button(actions,text='Run Full K-Means Benchmark',command=self.run_full_kmeans).grid(row=1,column=2,padx=5,pady=5,sticky='ew')
        ttk.Button(actions,text='Correctness Tests',command=self.run_tests).grid(row=1,column=0,padx=5,pady=5,sticky='ew')
        ttk.Button(actions,text='Dask Fault-Tolerance Demo',command=self.run_fault).grid(row=1,column=1,padx=5,pady=5,sticky='ew')
        ttk.Button(actions,text='Generate PDF Report',command=self.run_report).grid(row=2,column=0,padx=5,pady=5,sticky='ew')
        ttk.Button(actions,text='Portfolio 100K / 1M / 10M Benchmark',command=self.run_portfolio_benchmark).grid(row=2,column=1,padx=5,pady=5,sticky='ew')
        ttk.Button(actions,text='K-Means K = 2 / 4 / 6 Sweep',command=self.run_kmeans_k_sweep).grid(row=2,column=2,padx=5,pady=5,sticky='ew')
        ttk.Button(actions,text='Graph Density Study',command=self.run_graph_density).grid(row=3,column=0,padx=5,pady=5,sticky='ew')
        for c in range(3): actions.columnconfigure(c,weight=1)
        ttk.Label(self.configure_tab,text='TIP: Compare ALL 3 Modes ignores the Execution mode dropdown and runs Sequential + Multi-core + Dask on the SAME problem, algorithm and dataset. See comparison charts and explanation in Results & Charts. The selected Chunk Size is respected by BFS and Shortest Path as well.',style='Sub.TLabel').pack(anchor='w',pady=8)

    def _update_problem_fields(self):
        """Keep only the controls relevant to the selected workload visible."""
        is_graph = self.problem.get() == 'Graph Processing'
        if self.algorithm_label_widget is not None and self.algorithm_widget is not None:
            if is_graph:
                self.algorithm_label_widget.grid()
                self.algorithm_widget.grid()
            else:
                self.algorithm_label_widget.grid_remove()
                self.algorithm_widget.grid_remove()
        if self.k_label_widget is not None and self.k_widget is not None:
            if self.problem.get() == 'Portfolio Monte Carlo':
                self.k_label_widget.grid_remove()
                self.k_widget.grid_remove()
            else:
                self.k_label_widget.grid()
                self.k_widget.grid()
                label = 'K (number of clusters)' if self.problem.get() == 'K-Means' else 'Graph average degree factor'
                self.k_label_widget.configure(text=label)

    def _build_advanced(self):
        hero=tk.Frame(self.advanced_tab,bg='#14243a',highlightbackground='#294765',highlightthickness=1)
        hero.pack(fill='x',pady=(0,12))
        tk.Label(hero,text='ADVANCED EXECUTION LAB',bg='#14243a',fg='#ffffff',font=('Segoe UI',18,'bold')).pack(anchor='w',padx=18,pady=(14,2))
        tk.Label(hero,text='Compare scheduling, dynamic load balancing, chunk optimization and retry recovery across all three execution engines.',bg='#14243a',fg='#a9bfd7',font=('Segoe UI',9),wraplength=900,justify='left').pack(anchor='w',padx=18,pady=(0,14))
        controls=ttk.LabelFrame(self.advanced_tab,text='Advanced experiment setup',padding=14); controls.pack(fill='x')
        fields=[('Operation',self.advanced_operation,['All operations','Scheduling','Load Balancing','Chunk Optimization','Fault Tolerance (retry test)']),
                ('Tasks',self.advanced_tasks,['12','24','48','96']),('Workload scale',self.advanced_workload,['10000','30000','60000','100000']),
                ('Workers',self.advanced_workers,['2','3','4','8']),('Chunk size',self.advanced_chunk,['1','2','4','8','16']),
                ('Repeats',self.advanced_repeats,['1','3','5']),('Scheduling policy',self.advanced_scheduling,['both','static','dynamic'])]
        for i,(label,var,values) in enumerate(fields):
            row,col=divmod(i,2)
            ttk.Label(controls,text=label).grid(row=row,column=col*2,sticky='w',padx=(8,5),pady=7)
            ttk.Combobox(controls,textvariable=var,values=values,state='readonly',width=25).grid(row=row,column=col*2+1,sticky='ew',padx=(0,20),pady=7)
        controls.columnconfigure(1,weight=1); controls.columnconfigure(3,weight=1)
        actions=ttk.Frame(self.advanced_tab); actions.pack(fill='x',pady=12)
        ttk.Button(actions,text='Run Comparison: Sequential vs Multi-core vs Dask',command=self.run_advanced_benchmark).pack(side='left',padx=(0,8))
        ttk.Button(actions,text='Open Latest Advanced Results',command=self.open_advanced_results).pack(side='left',padx=8)
        ttk.Button(actions,text='Worker Recovery Demo (safe)',command=self.run_fault).pack(side='left',padx=8)
        ttk.Label(self.advanced_tab,text='Scheduling and Load Balancing compare Static vs Dynamic automatically when policy=both. Chunk Optimization sweeps the selected size plus 1, 4 and 8. Fault Tolerance (retry test) injects one task failure; the separate Worker Recovery Demo removes a worker while work is active.',style='Sub.TLabel',wraplength=1000).pack(anchor='w',pady=(0,8))
        self.advanced_chart_frame=ttk.LabelFrame(self.advanced_tab,text='Advanced performance visualizations',padding=8)
        self.advanced_chart_frame.pack(fill='both',expand=True,pady=4)
        self.advanced_chart_images=[]
        self.refresh_advanced_charts()

    def _render_chart_gallery(self, parent, chart_items, empty_message):
        """Render complete, readable charts in a scrollable, one-column gallery."""
        for child in parent.winfo_children():
            child.destroy()
        gallery_images = []
        parent._gallery_images = gallery_images

        outer = tk.Frame(parent, bg='#111c2e')
        outer.pack(fill='both', expand=True)
        canvas = tk.Canvas(outer, bg='#111c2e', highlightthickness=0, borderwidth=0)
        ybar = ttk.Scrollbar(outer, orient='vertical', command=canvas.yview)
        xbar = ttk.Scrollbar(parent, orient='horizontal', command=canvas.xview)
        canvas.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        ybar.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        xbar.pack(side='bottom', fill='x')

        inner = tk.Frame(canvas, bg='#111c2e')
        window_id = canvas.create_window((0, 0), window=inner, anchor='nw')
        inner.bind('<Configure>', lambda _e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(window_id, width=max(e.width, 760)))

        def wheel(event):
            if getattr(event, 'delta', 0):
                canvas.yview_scroll(int(-event.delta / 120), 'units')
            elif getattr(event, 'num', None) == 4:
                canvas.yview_scroll(-3, 'units')
            elif getattr(event, 'num', None) == 5:
                canvas.yview_scroll(3, 'units')

        def bind_wheel(_event=None):
            canvas.bind_all('<MouseWheel>', wheel)
            canvas.bind_all('<Button-4>', wheel)
            canvas.bind_all('<Button-5>', wheel)

        def unbind_wheel(_event=None):
            canvas.unbind_all('<MouseWheel>')
            canvas.unbind_all('<Button-4>')
            canvas.unbind_all('<Button-5>')

        canvas.bind('<Enter>', bind_wheel)
        canvas.bind('<Leave>', unbind_wheel)

        if not chart_items:
            tk.Label(inner, text=empty_message, bg='#111c2e', fg='#9fb2c9',
                     font=('Segoe UI', 10), justify='left', wraplength=900).pack(
                         anchor='w', padx=18, pady=20)
            return

        tk.Label(inner, text=f'{len(chart_items)} chart(s) available  •  Click “View large” or double-click a chart to inspect it', bg='#111c2e',
                 fg='#9fb2c9', font=('Segoe UI', 9)).pack(anchor='w', padx=12, pady=(8, 2))

        for index, (title, path) in enumerate(chart_items, start=1):
            card = tk.Frame(inner, bg='#0d1929', highlightbackground='#294765', highlightthickness=1)
            card.pack(fill='x', padx=9, pady=8)
            top = tk.Frame(card, bg='#0d1929')
            top.pack(fill='x', padx=12, pady=(9, 5))
            tk.Label(top, text=f'{index}. {title}', bg='#0d1929', fg='#e6edf7',
                     font=('Segoe UI', 11, 'bold'), anchor='w').pack(side='left', fill='x', expand=True)
            try:
                with Image.open(path) as source:
                    original_size = source.size
                    image = source.convert('RGB')
                    resampling = getattr(Image, 'Resampling', Image)
                    # Keep the full image and its aspect ratio; never crop chart edges.
                    image.thumbnail((1180, 820), resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(image)
                gallery_images.append(photo)
                # Avoid platform-specific cursor names; the image itself remains clickable.
                image_label = tk.Label(card, image=photo, bg='#0d1929', borderwidth=0)
                image_label.configure(takefocus=True)
                image_label.pack(padx=10, pady=(2, 8), anchor='center')
                image_label.bind('<Double-Button-1>', lambda _e, p=path, t=title: self._open_chart_zoom(p, t))
                tk.Label(card, text=f'Original size: {original_size[0]} × {original_size[1]} px  •  {Path(path).name}',
                         bg='#0d1929', fg='#8296b1', font=('Segoe UI', 8)).pack(anchor='w', padx=12, pady=(0, 8))
                ttk.Button(top, text='View large', command=lambda p=path, t=title: self._open_chart_zoom(p, t)).pack(side='right', padx=(8, 0))
            except Exception as exc:
                error_box = tk.Frame(card, bg='#3a2028')
                error_box.pack(fill='x', padx=12, pady=12)
                tk.Label(error_box, text='Chart preview could not be rendered', bg='#3a2028', fg='#ffd5d5',
                         font=('Segoe UI', 10, 'bold')).pack(anchor='w', padx=10, pady=(8, 2))
                tk.Label(error_box, text=f'{Path(path).name}\n{type(exc).__name__}: {exc}', bg='#3a2028', fg='#f2c7c7',
                         wraplength=950, justify='left').pack(anchor='w', padx=10, pady=(0, 8))
                ttk.Button(error_box, text='Open original chart', command=lambda p=path: self._open_file(p)).pack(anchor='w', padx=10, pady=(0, 8))

    def _open_chart_zoom(self, path, title):
        """Open a chart with fit, 100%, zoom and scroll controls."""
        try:
            win = tk.Toplevel(self)
            win.title(f'Chart details — {title}')
            win.geometry('1280x860')
            win.minsize(760, 540)
            win.configure(bg='#111c2e')

            with Image.open(path) as source:
                original = source.convert('RGB')
            original_size = original.size
            state = {'scale': 1.0, 'photo': None, 'image_id': None}

            header = tk.Frame(win, bg='#111c2e')
            header.pack(fill='x', padx=16, pady=(12, 8))
            tk.Label(header, text=title, bg='#111c2e', fg='#ffffff',
                     font=('Segoe UI', 14, 'bold')).pack(side='left')
            controls = tk.Frame(win, bg='#111c2e')
            controls.pack(fill='x', padx=16, pady=(0, 10))
            zoom_label = tk.Label(controls, text='100%', bg='#111c2e', fg='#b9c9dc',
                                  font=('Segoe UI', 9, 'bold'))
            zoom_label.pack(side='left', padx=(8, 0))

            body = tk.Frame(win, bg='#111c2e')
            body.pack(fill='both', expand=True, padx=12, pady=(0, 10))
            view = tk.Canvas(body, bg='#0b1626', highlightthickness=0, bd=0)
            ybar = ttk.Scrollbar(body, orient='vertical', command=view.yview)
            xbar = ttk.Scrollbar(body, orient='horizontal', command=view.xview)
            view.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
            ybar.pack(side='right', fill='y')
            view.pack(side='left', fill='both', expand=True)
            xbar.pack(side='bottom', fill='x')

            def draw(scale):
                scale = max(0.25, min(3.0, float(scale)))
                state['scale'] = scale
                w = max(1, int(original.width * scale))
                h = max(1, int(original.height * scale))
                resampling = getattr(Image, 'Resampling', Image)
                rendered = original.resize((w, h), resampling.LANCZOS)
                photo = ImageTk.PhotoImage(rendered)
                state['photo'] = photo
                if state['image_id'] is None:
                    state['image_id'] = view.create_image(12, 12, image=photo, anchor='nw')
                else:
                    view.itemconfigure(state['image_id'], image=photo)
                view.configure(scrollregion=(0, 0, w + 24, h + 24))
                zoom_label.configure(text=f'{round(scale * 100)}%')

            def fit_to_window():
                win.update_idletasks()
                available_w = max(300, view.winfo_width() - 28)
                available_h = max(250, view.winfo_height() - 28)
                draw(min(available_w / original.width, available_h / original.height, 1.0))
                view.xview_moveto(0)
                view.yview_moveto(0)

            ttk.Button(controls, text='− Zoom out', command=lambda: draw(state['scale'] / 1.2)).pack(side='left', padx=3)
            ttk.Button(controls, text='+ Zoom in', command=lambda: draw(state['scale'] * 1.2)).pack(side='left', padx=3)
            ttk.Button(controls, text='100%', command=lambda: draw(1.0)).pack(side='left', padx=3)
            ttk.Button(controls, text='Fit to window', command=fit_to_window).pack(side='left', padx=3)
            ttk.Button(controls, text='Open original image', command=lambda p=path: self._open_file(p)).pack(side='right', padx=3)
            tk.Label(win, text=f'Original resolution: {original_size[0]} × {original_size[1]} px  •  Use zoom and scroll to inspect labels and values',
                     bg='#111c2e', fg='#9fb2c9', font=('Segoe UI', 9)).pack(anchor='w', padx=16, pady=(0, 10))
            win.after(80, fit_to_window)
        except Exception as exc:
            messagebox.showerror('Chart display error', f'Could not open this chart.\n\n{exc}')

    def _open_file(self, path):
        try:
            if os.name == 'nt':
                os.startfile(str(path))
            else:
                webbrowser.open(Path(path).resolve().as_uri())
        except Exception as exc:
            messagebox.showerror('Open file failed', str(exc))

    def refresh_advanced_charts(self):
        if not hasattr(self, 'advanced_chart_frame'):
            return
        base = ROOT / 'results' / 'advanced_sessions'
        folders = [p for p in base.glob('*') if p.is_dir()] if base.exists() else []
        latest = max(folders, key=lambda p: p.stat().st_mtime) if folders else None
        chart_items = []
        if latest:
            titles = {
                'chart1_advanced_execution.png': 'Execution time by operation and execution mode',
                'chart2_advanced_speedup.png': 'Speedup and parallel efficiency',
                'chart3_worker_distribution.png': 'Worker task distribution / load balance',
                'chart4_advanced_worker_timeline.png': 'Actual worker task timeline (start/end)',
            }
            chart_items = [(title, latest / name) for name, title in titles.items() if (latest / name).exists()]
        self._render_chart_gallery(self.advanced_chart_frame, chart_items,
            'No Advanced Lab charts yet. Run an Advanced comparison; execution time, speedup, efficiency, worker distribution and the actual task timeline will appear here.')

    def run_advanced_benchmark(self):
        try:
            operation_map={'All operations':'all','Scheduling':'scheduling','Load Balancing':'load_balancing',
                           'Chunk Optimization':'chunk_optimization','Fault Tolerance (retry test)':'fault_tolerance'}
            args=[sys.executable,'-u','run_advanced_benchmark.py','--operation',operation_map[self.advanced_operation.get()],
                  '--tasks',str(self._int(self.advanced_tasks,'Tasks')),'--workload-scale',str(self._int(self.advanced_workload,'Workload scale')),
                  '--workers',str(self._int(self.advanced_workers,'Workers')),'--chunk-sizes',','.join(sorted(set([self.advanced_chunk.get(),'1','4','8']),key=int)),
                  '--repeats',str(self._int(self.advanced_repeats,'Repeats')),'--seed','42','--scheduling',self.advanced_scheduling.get()]
            self._start(args,'Advanced comparison across Sequential / Multi-core / Dask')
        except Exception as exc: messagebox.showerror('Invalid advanced configuration',str(exc))

    def open_advanced_results(self):
        base=ROOT/'results'/'advanced_sessions'
        folders=sorted((p for p in base.glob('*') if p.is_dir()),key=lambda p:p.stat().st_mtime) if base.exists() else []
        if not folders:
            messagebox.showinfo('Advanced Results','Run an Advanced Lab experiment first.'); return
        path=folders[-1]
        if os.name=='nt': os.startfile(path)
        else: webbrowser.open(path.as_uri())

    def _build_monitor(self):
        stats=ttk.LabelFrame(self.monitor_tab,text='Live execution metrics',padding=12); stats.pack(fill='x')
        metric_vars=[self.cpu,self.ram,self.elapsed,self.worker_state,self.current_mode,self.completed,self.failed]
        for i,var in enumerate(metric_vars):
            ttk.Label(stats,textvariable=var,font=('Segoe UI',10,'bold')).grid(row=i//4,column=i%4,padx=12,pady=8,sticky='w')
        self.progress=ttk.Progressbar(self.monitor_tab,mode='determinate',maximum=100); self.progress.pack(fill='x',pady=(14,5))
        self.progress_label=ttk.Label(self.monitor_tab,text='Waiting for an experiment',style='Sub.TLabel'); self.progress_label.pack(anchor='w')
        details=ttk.Frame(self.monitor_tab); details.pack(fill='x',pady=(12,4))
        self.monitor_algorithm=tk.StringVar(value='Algorithm: --'); self.monitor_mode=tk.StringVar(value='Execution mode: --'); self.monitor_workers=tk.StringVar(value='Configured workers: --'); self.monitor_status=tk.StringVar(value='Run status: Idle')
        for i,var in enumerate([self.monitor_algorithm,self.monitor_mode,self.monitor_workers,self.monitor_status]):
            ttk.Label(details,textvariable=var,font=('Segoe UI',10,'bold')).grid(row=0,column=i,padx=10,pady=5,sticky='w')
        actions=ttk.Frame(self.monitor_tab); actions.pack(fill='x',pady=5)
        ttk.Button(actions,text='Open Dask Dashboard',command=self.open_dashboard).pack(side='left',padx=(0,6))
        ttk.Button(actions,text='Open Latest Worker Timeline CSV',command=self.open_worker_timeline).pack(side='left',padx=6)
        ttk.Label(self.monitor_tab,text='Active Python / Dask child processes',style='Sub.TLabel').pack(anchor='w',pady=(8,4))
        self.worker_tree=ttk.Treeview(self.monitor_tab,columns=('pid','cpu','memory','state'),show='headings',height=4)
        for col,title,width in [('pid','Process ID',130),('cpu','CPU %',100),('memory','RAM MB',120),('state','Status',180)]:
            self.worker_tree.heading(col,text=title); self.worker_tree.column(col,width=width,anchor='center')
        self.worker_tree.pack(fill='x',pady=(0,8))
        ttk.Label(self.monitor_tab,text='Execution log and worker-recovery events (expected recovery messages are informational)' ,style='Sub.TLabel').pack(anchor='w',pady=(4,5))
        self.log=tk.Text(self.monitor_tab,bg='#07111f',fg='#d8e7f7',insertbackground='white',relief='flat',font=('Consolas',9),wrap='word',height=18)
        self.log.pack(fill='both',expand=True)

    def _build_results(self):
        bar = ttk.Frame(self.results_tab)
        bar.pack(fill='x', pady=(0, 8))
        ttk.Button(bar, text='Refresh', command=self.refresh_results).pack(side='left', padx=4)
        ttk.Button(bar, text='Export CSV', command=self.export_csv).pack(side='left', padx=4)
        ttk.Button(bar, text='Open Results Folder', command=self.open_results).pack(side='left', padx=4)
        ttk.Button(bar, text='Open Worker Timeline', command=self.open_worker_timeline).pack(side='left', padx=4)
        self.results_notebook = ttk.Notebook(self.results_tab)
        self.results_notebook.pack(fill='both', expand=True)
        history_tab = ttk.Frame(self.results_notebook, padding=8)
        charts_tab = ttk.Frame(self.results_notebook, padding=8)
        self.results_notebook.add(history_tab, text='  Run History  ')
        self.results_notebook.add(charts_tab, text='  Charts & Analysis  ')
        cols = ('problem', 'algorithm', 'mode', 'size', 'workers', 'chunk_size', 'execution_time_s', 'status')
        self.tree = ttk.Treeview(history_tab, columns=cols, show='headings', height=22)
        for col in cols:
            self.tree.heading(col, text=col.replace('_', ' ').title())
            self.tree.column(col, width=125, anchor='center')
        ybar = ttk.Scrollbar(history_tab, orient='vertical', command=self.tree.yview)
        xbar = ttk.Scrollbar(history_tab, orient='horizontal', command=self.tree.xview)
        self.tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        self.tree.pack(side='left', fill='both', expand=True)
        ybar.pack(side='right', fill='y')
        xbar.pack(side='bottom', fill='x')
        self.analysis_frame = ttk.LabelFrame(charts_tab, text='Experiment explanation — what do these results mean?', padding=10)
        self.analysis_frame.pack(fill='x', pady=(0, 8))
        self.analysis_text = tk.Text(self.analysis_frame, height=8, wrap='word', bg='#0b1626', fg='#e6edf7',
                                     insertbackground='white', relief='flat', font=('Segoe UI', 10), padx=10, pady=8)
        self.analysis_text.pack(fill='x', expand=True)
        self.analysis_text.configure(state='disabled')
        self.chart_frame = ttk.LabelFrame(charts_tab, text='Charts — complete view, zoom and scroll', padding=8)
        self.chart_frame.pack(fill='both', expand=True)
        self.chart_images = []
        self.chart_labels = []
        self.refresh_results()

    def _log(self,msg): self.log.insert('end',msg); self.log.see('end')
    def _dask_ready(self):
        try:
            import dask.distributed  # noqa: F401
            return True
        except Exception as exc:
            messagebox.showerror(
                'Dask is not ready',
                'This operation needs Dask Distributed in the same Python used to launch the GUI.\n\n'
                'Run this command in the project terminal:\n'
                'py -m pip install "dask[distributed]" bokeh\n\n'
                f'Detected problem: {type(exc).__name__}: {exc}'
            )
            return False

    def _start(self,args,label):
        needs_dask = ('--mode' in args and args[args.index('--mode') + 1] == 'dask') or any(
            word in label.lower() for word in ('full graph benchmark', 'full k-means benchmark',
                                               'portfolio monte carlo benchmark', 'advanced comparison',
                                               'graph density study', 'worker recovery')
        )
        if needs_dask and not self._dask_ready():
            return
        if self.proc and self.proc.poll() is None: messagebox.showwarning('Busy','An experiment is already running.'); return
        self.log.delete('1.0','end'); self.dashboard_url=None; self.dashboard_state.set('Waiting for a Dask dashboard...'); self.started_at=time.time(); self.last_progress=(0,1); self.progress['value']=0
        self.status.set('Running: '+label); self.progress_label.configure(text=label); self.monitor_status.set('Run status: Running'); self.monitor_algorithm.set('Experiment: '+label)
        self.show_screen('monitor')
        def worker():
            try:
                child_env=os.environ.copy(); child_env['PYTHONIOENCODING']='utf-8'
                self.proc=subprocess.Popen(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1,env=child_env)
                for line in self.proc.stdout:
                    if 'DASHBOARD_URL=' in line:
                        try:
                            self.dashboard_url=line.split('DASHBOARD_URL=',1)[1].strip()
                            self.after(0,self.dashboard_state.set,'Active: '+self.dashboard_url)
                            self.after(0,self._dashboard_started,self.dashboard_url)
                        except Exception: pass
                    elif 'DASHBOARD_STOPPED' in line:
                        self.dashboard_url=None
                        self.after(0,self.dashboard_state.set,'Dask run ended — dashboard closed')
                    if line.startswith('MONITOR '):
                        try:
                            m=json.loads(line[8:]); self.after(0,self._set_monitor,m)
                        except Exception: pass
                    if line.startswith('PROGRESS '):
                        try:
                            frac=line.split()[1]; a,b=map(int,frac.split('/')); self.last_progress=(a,b)
                            self.after(0,self._set_progress,a,b,line.strip())
                        except Exception: pass
                    if any(tag in line.upper() for tag in ('FAILURE_DETECTED','WORKER_FAILURE','RECOVER','RESTART')):
                        self.after(0,self.monitor_status.set,'Run status: Worker failure / recovery event')
                    self.after(0,self._log,line)
                code=self.proc.wait(); self.after(0,self.status.set,f'{label} finished (exit {code})'); self.after(0,self.monitor_status.set,f'Run status: Finished ({code})')
                self.dashboard_url = None
                self.after(0,self.dashboard_state.set,'Not running — start a Dask execution to open the dashboard')
                self.after(0,self._log,f'\n[Process finished: exit code {code}]\n'); self.after(0,self.refresh_results); self.after(0,self.refresh_advanced_charts)
                if code == 0 and any(word in label.lower() for word in ('benchmark','comparison','graph density','selected experiment')):
                    self.after(150,self.show_latest_charts)
            except Exception as e: self.after(0,self._log,f'ERROR: {e}\n'); self.after(0,self.status.set,'Failed')
        threading.Thread(target=worker,daemon=True).start()

    def show_latest_charts(self):
        self.show_screen('results')
        if hasattr(self, 'results_notebook'):
            self.results_notebook.select(1)

    def _dashboard_started(self,url):
        # Do not open a new browser tab for every Dask repeat. The dashboard is
        # tied to that run's LocalCluster and becomes unavailable when it closes;
        # repeated automatic tabs can leave stale Bokeh sessions behind.
        self.dashboard_state.set('Active during this run: '+url)
        self._log(f'\n[Dask Dashboard is ready: {url}\nClick the Open Dashboard button while the experiment is still running.]\n')

    def _set_monitor(self,m):
        self.current_mode.set('Mode: '+str(m.get('mode','--'))); self.monitor_mode.set('Execution mode: '+str(m.get('mode','--'))); self.monitor_algorithm.set('Algorithm: '+str(m.get('algorithm','--'))); self.monitor_workers.set('Configured workers: '+str(m.get('workers','--'))); self.completed.set('Completed tasks: '+str(m.get('completed_tasks',0))); self.failed.set('Failed tasks: '+str(m.get('failed_tasks',0)))

    def _set_progress(self,a,b,label):
        self.progress['value']=100*a/max(b,1); self.progress_label.configure(text=label)
        parts=label.split('|')
        if len(parts)>1: self.current_mode.set('Mode: '+parts[-1].strip())

    def _monitor_tick(self):
        try:
            if self.proc and self.proc.poll() is None:
                parent=psutil.Process(self.proc.pid); children=parent.children(recursive=True)
                mem=0; cpu=0
                for p in [parent]+children:
                    try: mem+=p.memory_info().rss; cpu+=p.cpu_percent(None)
                    except (psutil.NoSuchProcess,psutil.AccessDenied): pass
                self.cpu.set(f'CPU: {cpu:.1f}%'); self.ram.set(f'RAM: {mem/1024**2:.1f} MB')
                self.elapsed.set(f'Elapsed: {time.time()-self.started_at:.1f} s'); self.worker_state.set(f'Child processes (incl. scheduler/nanny): {len(children)}')
                if hasattr(self,'worker_tree'):
                    for item in self.worker_tree.get_children(): self.worker_tree.delete(item)
                    for child in children:
                        try:
                            self.worker_tree.insert('','end',values=(child.pid,f'{child.cpu_percent(None):.1f}',f'{child.memory_info().rss/1024**2:.1f}','Running'))
                        except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            elif self.started_at:
                self.elapsed.set(f'Elapsed: {time.time()-self.started_at:.1f} s')
        except Exception: pass
        self.after(1000,self._monitor_tick)

    def _int(self,var,name,minimum=1):
        v=int(var.get())
        if v<minimum: raise ValueError(f'{name} must be >= {minimum}')
        return v
    def browse_data(self):
        path=filedialog.askopenfilename(title='Select input dataset',filetypes=[('Supported datasets','*.csv *.json'),('CSV files','*.csv'),('JSON files','*.json'),('All files','*.*')])
        if path: self.data_file.set(path)
    def run_selected(self):
        try:
            size=self._int(self.size,'Dataset size'); workers=self._int(self.workers,'Workers'); chunk=self._int(self.chunk,'Chunk size')
            reps=self._int(self.repeats,'Repetitions'); seed=self._int(self.seed,'Seed',0); k=self._int(self.k,'K')
            if self.problem.get()=='Graph Processing':
                algo=self.algorithm.get().lower().replace(' ','_')
            elif self.problem.get()=='K-Means':
                algo='K-Means'
            else:
                algo='Portfolio Risk'
            args=[sys.executable,'-u','run_experiment_gui.py','--problem',self.problem.get(),'--algorithm',algo,'--mode',self.mode.get(),'--size',str(size),'--workers',str(workers),'--chunk',str(chunk),'--seed',str(seed),'--k',str(k),'--scheduling',self.scheduling.get(),'--repeats',str(reps)]
            if self.data_file.get().strip(): args += ['--data-file',self.data_file.get().strip()]
            self._start(args,'Selected experiment')
        except Exception as e: messagebox.showerror('Invalid configuration',str(e))
    def run_compare_all(self):
        """Run the selected workload through Sequential, Multi-core and Dask."""
        try:
            size = self._int(self.size, 'Dataset size / graph nodes')
            workers = self._int(self.workers, 'Workers')
            chunk = self._int(self.chunk, 'Chunk size')
            reps = self._int(self.repeats, 'Repetitions')
            seed = self._int(self.seed, 'Seed', 0)
            k = self._int(self.k, 'K / graph degree')
            algorithm = (self.algorithm.get().lower().replace(' ', '_') if self.problem.get() == 'Graph Processing'
                        else ('K-Means' if self.problem.get() == 'K-Means' else 'Portfolio Risk'))
            args = [sys.executable, '-u', 'run_compare_modes.py', '--problem', self.problem.get(),
                    '--algorithm', algorithm, '--size', str(size), '--workers', str(workers),
                    '--chunk', str(chunk), '--seed', str(seed), '--k', str(k),
                    '--scheduling', self.scheduling.get(), '--repeats', str(reps)]
            if self.data_file.get().strip():
                args += ['--data-file', self.data_file.get().strip()]
            self._start(args, f'Three-mode comparison: {self.problem.get()} / {algorithm}')
        except Exception as exc:
            messagebox.showerror('Invalid comparison setup', str(exc))

    def run_graph_full(self):
        try:
            args=[sys.executable,'-u','run_graph_benchmark.py','--nodes',str(self._int(self.size,'Nodes')),'--degree',str(self._int(self.k,'Graph average degree')),'--workers',str(self._int(self.workers,'Workers')),'--chunk',str(self._int(self.chunk,'Chunk')),'--repeats',str(self._int(self.repeats,'Repetitions')),'--seed',str(self._int(self.seed,'Seed',0)),'--scheduling',self.scheduling.get()]
            if self.data_file.get().strip(): args += ['--data-file',self.data_file.get().strip()]
            self._start(args,'Full graph benchmark: BFS, Shortest Path, PageRank and Degree Centrality')
        except Exception as e: messagebox.showerror('Invalid configuration',str(e))
    def run_full_kmeans(self): self._start([sys.executable,'-u','generate_results_and_charts.py'],'Full K-Means benchmark')
    def run_portfolio_benchmark(self): self._start([sys.executable,'-u','run_portfolio_benchmark.py'],'Portfolio Monte Carlo benchmark: 100K / 1M / 10M')
    def run_kmeans_k_sweep(self): self._start([sys.executable,'-u','run_kmeans_k_sweep.py'],'K-Means K sweep: 2 / 4 / 6')
    def run_graph_density(self): self._start([sys.executable,'-u','run_graph_density_study.py','--nodes',str(self._int(self.size,'Nodes')),'--workers',str(self._int(self.workers,'Workers')),'--chunk',str(self._int(self.chunk,'Chunk')),'--repeats',str(self._int(self.repeats,'Repetitions')),'--degrees','4,8,16','--scheduling',self.scheduling.get()],'Graph density study')
    def run_tests(self): self._start([sys.executable,'-u','run_tests.py'],'Correctness test suite')
    def run_fault(self):
        if not messagebox.askyesno('Worker recovery demonstration', 'This is a controlled Dask worker-restart test. One worker will be restarted while tasks are running; Dask retries/reschedules eligible unfinished tasks and the demo verifies final outputs.\n\nContinue?'):
            return
        self._start([sys.executable,'-u','-m','advanced.fault_tolerance'],'Dask safe worker recovery demonstration')
    def run_report(self): self._start([sys.executable,'-u','generate_report.py'],'PDF report generation')
    def stop_process(self):
        if self.proc and self.proc.poll() is None:
            try:
                parent=psutil.Process(self.proc.pid)
                for child in parent.children(recursive=True):
                    try: child.terminate()
                    except psutil.NoSuchProcess: pass
                parent.terminate()
            except psutil.NoSuchProcess: pass
            self.status.set('Stop requested'); self._log('\n[Stop requested; worker processes terminated]\n')
    def refresh_results(self):
        for item in self.tree.get_children(): self.tree.delete(item)
        f=ROOT/'results'/'gui_experiments.csv'
        if f.exists():
            try:
                df=pd.read_csv(f).tail(500)
                for _,r in df.iterrows(): self.tree.insert('','end',values=[r.get(c,'') for c in self.tree['columns']])
            except Exception as e: self._log(f'Could not read history: {e}\n')
        graph_base=ROOT/'results'/'graph_sessions'
        if graph_base.exists():
            for session in sorted(graph_base.glob('*'))[-3:]:
                run_file=session/'graph_runs.csv'
                if run_file.exists():
                    try:
                        gd=pd.read_csv(run_file).tail(200)
                        for _,r in gd.iterrows():
                            values=['Graph Processing',r.get('algorithm',''),r.get('mode',''),r.get('nodes',''),r.get('workers',''),r.get('chunk_size',''),r.get('execution_time_s',''),r.get('status','')]
                            self.tree.insert('','end',values=values)
                    except Exception: pass
        # Add recent portfolio Monte Carlo runs.
        portfolio_base=ROOT/'results'/'portfolio_sessions'
        if portfolio_base.exists():
            for session in sorted(portfolio_base.glob('*'))[-2:]:
                run_file=session/'portfolio_runs.csv'
                if run_file.exists():
                    try:
                        data=pd.read_csv(run_file).tail(100)
                        for _,r in data.iterrows():
                            values=['Portfolio Monte Carlo','Portfolio Risk',r.get('mode',''),r.get('size',''),r.get('workers',''),r.get('chunk_size',''),r.get('execution_time',''),r.get('status','Success')]
                            self.tree.insert('','end',values=values)
                    except Exception: pass
        k_base=ROOT/'results'/'kmeans_k_sessions'
        if k_base.exists():
            for session in sorted(k_base.glob('*'))[-2:]:
                run_file=session/'kmeans_k_sweep.csv'
                if run_file.exists():
                    try:
                        data=pd.read_csv(run_file).tail(100)
                        for _,r in data.iterrows():
                            values=['K-Means',f"K={r.get('k','')}",r.get('mode',''),r.get('dataset_size',''),r.get('workers',''),r.get('chunk_size',''),r.get('execution_time_s',''),r.get('status','')]
                            self.tree.insert('','end',values=values)
                    except Exception: pass
        self.refresh_experiment_explanation()
        self.refresh_charts()

    def refresh_experiment_explanation(self):
        """Explain the newest successful selected experiment using measured CSV values only."""
        lines = []
        source = ROOT / 'results' / 'gui_experiments.csv'
        try:
            if not source.exists():
                lines = ['No completed selected experiment yet. Run an experiment and the explanation will appear here.']
            else:
                data = pd.read_csv(source)
                if data.empty or 'execution_time_s' not in data.columns:
                    lines = ['There are no timing results to explain yet.']
                else:
                    data['execution_time_s'] = pd.to_numeric(data['execution_time_s'], errors='coerce')
                    latest_any = data.iloc[-1]
                    failed_rows = pd.DataFrame()
                    if 'comparison_session' in data.columns and pd.notna(latest_any.get('comparison_session')):
                        session_id = latest_any.get('comparison_session')
                        data = data[data['comparison_session'].astype(str) == str(session_id)]
                    elif 'comparison_session' in data.columns:
                        data = data[data['comparison_session'].isna()]
                    if 'status' in data.columns:
                        failed_rows = data[~data['status'].astype(str).str.lower().eq('success')]
                        data = data[data['status'].astype(str).str.lower().eq('success')]
                    data = data.dropna(subset=['execution_time_s'])
                    if data.empty:
                        lines = ['The latest comparison did not produce successful timing measurements. Check the Live Monitor log for the failed mode.']
                    else:
                        latest = data.iloc[-1]
                        match_cols = [c for c in ('problem', 'algorithm', 'size', 'chunk_size', 'scheduling', 'k') if c in data.columns]
                        same = data.copy()
                        for col in match_cols:
                            same = same[same[col].astype(str) == str(latest[col])]
                        grouped = same.groupby('mode', dropna=False)['execution_time_s'].agg(['mean', 'count']).sort_values('mean')
                        problem = str(latest.get('problem', 'Experiment'))
                        algorithm = str(latest.get('algorithm', ''))
                        lines.append(f"LATEST EXPERIMENT: {problem} — {algorithm}")
                        lines.append(f"Dataset / simulations: {latest.get('size', 'N/A')} | Workers: {latest.get('workers', 'N/A')} | Chunk: {latest.get('chunk_size', 'N/A')} | Effective chunk: {latest.get('effective_chunk_size', latest.get('chunk_size', 'N/A'))} | Scheduling: {latest.get('scheduling', 'N/A')} | Repetitions: {same['repeat'].nunique() if 'repeat' in same.columns else len(same)}")
                        lines.append('Average execution time for the same problem and configuration:')
                        for mode, row in grouped.iterrows():
                            lines.append(f"  • {str(mode).upper()}: {row['mean']:.4f} seconds (based on {int(row['count'])} run(s))")
                        if {'speedup', 'efficiency'}.issubset(same.columns):
                            metrics = same.groupby('mode')[['speedup', 'efficiency']].mean(numeric_only=True)
                            for mode, metric in metrics.iterrows():
                                if pd.notna(metric.get('speedup')):
                                    lines.append(f"  • {str(mode).upper()} speedup: {metric['speedup']:.2f}× | efficiency: {metric['efficiency']:.2f}")
                        if 'correctness_pass' in same.columns:
                            checks = same['correctness_pass'].dropna().astype(str).str.lower()
                            if len(checks):
                                lines.append('Correctness comparison: ' + ('PASS — outputs match the Sequential reference.' if checks.eq('true').all() else 'WARNING — at least one mode differs from the Sequential reference.'))
                        fastest_mode = str(grouped.index[0]); fastest_time = float(grouped.iloc[0]['mean'])
                        lines.append(f"FASTEST OBSERVED: {fastest_mode.upper()} at {fastest_time:.4f} seconds.")
                        if 'sequential' in [str(x).lower() for x in grouped.index]:
                            seq_key = next(x for x in grouped.index if str(x).lower() == 'sequential')
                            seq_time = float(grouped.loc[seq_key, 'mean'])
                            if fastest_mode.lower() == 'sequential':
                                lines.append('Interpretation: Sequential was fastest for this configuration. Parallel/distributed startup and communication overhead may outweigh the benefit at this workload size.')
                            elif fastest_time > 0:
                                speedup = seq_time / fastest_time
                                gain = (seq_time - fastest_time) / seq_time * 100 if seq_time else 0
                                lines.append(f"Compared with Sequential, {fastest_mode.upper()} was {speedup:.2f}× as fast (about {gain:.1f}% less execution time).")
                        else:
                            lines.append('Interpretation: Only non-sequential modes are present for this exact configuration. Run the same setup in Sequential mode to calculate a valid speedup baseline.')
                        if len(grouped) == 1:
                            lines.append('Comparison note: Only one execution mode has been recorded for this setup. Run the same problem, dataset size, chunk size and scheduling with the other modes for a fair comparison.')
                        for _, failed in failed_rows.iterrows():
                            lines.append(f"MODE NOT COMPLETED: {str(failed.get('mode', 'unknown')).upper()} — {failed.get('error', 'see Live Monitor log')}")
                        lines.append('Important: This conclusion applies only to the configuration above. A different dataset size, worker count or chunk size can change which mode performs best.')
        except Exception as exc:
            lines = [f'Could not generate the experiment explanation: {exc}']
        self.analysis_text.configure(state='normal')
        self.analysis_text.delete('1.0', 'end')
        self.analysis_text.insert('1.0', '\n'.join(lines))
        self.analysis_text.configure(state='disabled')

    def _create_selected_run_chart(self):
        """Create an in-app chart for single selected runs (not only full suites)."""
        source = ROOT / 'results' / 'gui_experiments.csv'
        if not source.exists():
            return
        target_dir = ROOT / 'results' / 'gui_visuals'
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / 'selected_experiment_execution_time.png'
        if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
            return
        try:
            data = pd.read_csv(source)
            if data.empty or 'execution_time_s' not in data.columns:
                return
            data['execution_time_s'] = pd.to_numeric(data['execution_time_s'], errors='coerce')
            if 'status' in data.columns:
                data = data[data['status'].astype(str).str.lower().eq('success')]
            data = data.dropna(subset=['execution_time_s'])
            if data.empty:
                return
            # Compare only the latest workload/configuration; never mix different
            # algorithms, dataset sizes, chunk sizes or scheduling policies.
            latest = data.iloc[-1]
            if pd.notna(latest.get('comparison_session')):
                return
            for column in ('problem', 'algorithm', 'size', 'chunk_size', 'scheduling', 'k'):
                if column in data.columns:
                    data = data[data[column].astype(str) == str(latest[column])]
            if data.empty:
                return
            # If the latest matching configuration already has all three modes,
            # the dedicated comparison session has richer charts; do not replace
            # its gallery with this compact single-run chart.
            if data['mode'].astype(str).nunique() >= 3:
                return
            summary = data.groupby('mode', dropna=False)['execution_time_s'].mean().sort_values()
            labels = [str(mode).upper() for mode in summary.index]
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(12, 6.5), constrained_layout=True)
            bars = ax.barh(labels, summary.values)
            ax.set_title(f"{latest.get('problem', 'Experiment')} — {latest.get('algorithm', '')} | Same configuration")
            ax.set_xlabel('Execution time (seconds)')
            ax.grid(axis='x', alpha=.22)
            ax.bar_label(bars, fmt='%.3f s', padding=3, fontsize=8)
            fig.tight_layout()
            ax.set_title('Execution time comparison — latest matching configuration', fontsize=14, pad=14)
            ax.set_xlabel('Average execution time (seconds)')
            ax.set_ylabel('Execution mode')
            fig.savefig(target, dpi=190, bbox_inches='tight', facecolor='white')
            plt.close(fig)
        except Exception as exc:
            self._log(f'Could not create selected-run chart: {exc}\n')

    def refresh_charts(self):
        """Show the newest benchmark's PNG charts directly in the Results tab."""
        results = ROOT / 'results'
        self._create_selected_run_chart()
        self.refresh_experiment_explanation()
        excluded = {'archive_original', '__pycache__'}
        candidates = []
        if results.exists():
            for image_path in results.rglob('*.png'):
                if any(part in excluded for part in image_path.parts):
                    continue
                if image_path.is_file():
                    candidates.append(image_path.parent)
        latest = max(set(candidates), key=lambda folder: folder.stat().st_mtime) if candidates else None
        chart_items = []
        if latest:
            for path in sorted(latest.glob('*.png')):
                title = path.stem.replace('chart', 'Chart ').replace('_', ' ').replace('advanced ', 'Advanced ').title()
                chart_items.append((title, path))
        self._render_chart_gallery(self.chart_frame, chart_items,
            'No charts are available yet. Run a Full Graph Benchmark, Full K-Means Benchmark or Advanced Lab comparison. Charts will appear here automatically when the run finishes.')
        if latest and chart_items:
            ttk.Label(self.chart_frame, text=f'Latest session: {latest.name}  •  {latest.parent.name}',
                      style='Sub.TLabel').pack(anchor='w', padx=8, pady=(4, 0), before=self.chart_frame.winfo_children()[0])

    def open_worker_timeline(self):
        candidates=list((ROOT/'results').glob('**/worker_timeline.csv'))
        if not candidates:
            messagebox.showinfo('Worker Timeline','No worker timeline is available yet. Run a benchmark first.'); return
        latest=max(candidates,key=lambda p:p.stat().st_mtime)
        try: os.startfile(str(latest))
        except AttributeError: webbrowser.open(latest.as_uri())
        except Exception as e: messagebox.showerror('Open failed',str(e))

    def export_csv(self):
        results_dir=ROOT/'results'
        source=filedialog.askopenfilename(title='Choose experiment CSV to export',initialdir=results_dir,filetypes=[('CSV files','*.csv')])
        if not source: return
        destination=filedialog.asksaveasfilename(defaultextension='.csv',initialfile=Path(source).name,filetypes=[('CSV files','*.csv')])
        if destination:
            try: shutil.copyfile(source,destination); self.status.set('CSV exported: '+destination)
            except Exception as e: messagebox.showerror('Export failed',str(e))

    def open_results(self):
        p=ROOT/'results'; p.mkdir(exist_ok=True)
        if os.name=='nt': os.startfile(p)
        else: webbrowser.open(p.as_uri())
    def open_graph_charts(self):
        folders=sorted((ROOT/'results'/'graph_sessions').glob('*')) if (ROOT/'results'/'graph_sessions').exists() else []
        if not folders: messagebox.showinfo('No charts','Run the full graph benchmark first.'); return
        p=folders[-1]
        if os.name=='nt': os.startfile(p)
        else: webbrowser.open(p.as_uri())

if __name__=='__main__': ProjectGUI().mainloop()
