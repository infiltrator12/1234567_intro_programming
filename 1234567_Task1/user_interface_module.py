import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

class UserInterface:
    def __init__(self, loader: LoadDataset, similarity_obj: Similarity):
        self.loader = loader
        self.sim = similarity_obj
        self.root = tk.Tk()
        self.root.title('Music Similarity Explorer')
        self._build()

    def _build(self):
        frm = ttk.Frame(self.root, padding=10)
        frm.grid()

        ttk.Label(frm, text='Select metric:').grid(column=0, row=0, sticky='w')
        self.metric_var = tk.StringVar(value='cosine')
        metric_cb = ttk.Combobox(frm, textvariable=self.metric_var,
                                 values=['cosine', 'euclidean', 'manhattan', 'pearson'], state='readonly')
        metric_cb.grid(column=1, row=0)

        ttk.Label(frm, text='Mode:').grid(column=0, row=1, sticky='w')
        self.mode_var = tk.StringVar(value='track')
        mode_cb = ttk.Combobox(frm, textvariable=self.mode_var, values=['track', 'artist'], state='readonly')
        mode_cb.grid(column=1, row=1)

        ttk.Label(frm, text='Identifier 1:').grid(column=0, row=2, sticky='w')
        self.id1 = ttk.Entry(frm, width=50)
        self.id1.grid(column=1, row=2)

        ttk.Label(frm, text='Identifier 2:').grid(column=0, row=3, sticky='w')
        self.id2 = ttk.Entry(frm, width=50)
        self.id2.grid(column=1, row=3)

        compute_btn = ttk.Button(frm, text='Compute Similarity', command=self.compute)
        compute_btn.grid(column=0, row=4, columnspan=2, pady=8)

        ttk.Label(frm, text='Results:').grid(column=0, row=5, sticky='nw')
        self.out = scrolledtext.ScrolledText(frm, width=70, height=20)
        self.out.grid(column=0, row=6, columnspan=2)

        quit_btn = ttk.Button(frm, text='Quit', command=self.root.quit)
        quit_btn.grid(column=0, row=7, columnspan=2, pady=6)

    def _select_metric(self):
        m = self.metric_var.get()
        if m == 'cosine':
            return self.sim.cosine_similarity
        if m == 'euclidean':
            return self.sim.euclidean_similarity
        if m == 'manhattan':
            return self.sim.manhattan_similarity
        if m == 'pearson':
            return self.sim.pearson_similarity
        raise ValueError('Unknown metric')

    def compute(self):
        id1 = self.id1.get().strip()
        id2 = self.id2.get().strip()
        mode = self.mode_var.get()
        metric = self._select_metric()
        if not id1 or not id2:
            messagebox.showerror('Input error', 'Please enter both identifiers')
            return
        try:
            score = metric(id1, id2, mode=mode)
        except Exception as e:
            messagebox.showerror('Similarity error', str(e))
            return
        self.out.delete('1.0', tk.END)
        self.out.insert(tk.END,
                        f'Similarity score ({self.metric_var.get()}) between "{id1}" and "{id2}" [{mode}]: {score:.4f}\n\n')

        # show top 5 similar for each
        try:
            if mode == 'track':
                self.out.insert(tk.END, f'Top 5 similar tracks to {id1}:\n')
                for s, a, tid, name in self.sim.top_n_similar_tracks(id1, n=5, metric=metric):
                    self.out.insert(tk.END, f'  {name} (id={tid}) by {a} -> score={s:.4f}\n')
                self.out.insert(tk.END, '\n')
                self.out.insert(tk.END, f'Top 5 similar tracks to {id2}:\n')
                for s, a, tid, name in self.sim.top_n_similar_tracks(id2, n=5, metric=metric):
                    self.out.insert(tk.END, f'  {name} (id={tid}) by {a} -> score={s:.4f}\n')
            else:
                self.out.insert(tk.END, f'Top 5 similar artists to {id1}:\n')
                for s, artist in self.sim.top_n_similar_artists(id1, n=5, metric=metric):
                    self.out.insert(tk.END, f'  {artist} -> score={s:.4f}\n')
                self.out.insert(tk.END, '\n')
                self.out.insert(tk.END, f'Top 5 similar artists to {id2}:\n')
                for s, artist in self.sim.top_n_similar_artists(id2, n=5, metric=metric):
                    self.out.insert(tk.END, f'  {artist} -> score={s:.4f}\n')
        except Exception as e:
            self.out.insert(tk.END, f'Could not compute ranking: {e}\n')

    def run(self):
        self.root.mainloop()
