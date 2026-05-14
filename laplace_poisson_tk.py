import os
import tkinter as tk
from tkinter import messagebox

# для матплотлиба надо, чтобы он не пытался писать кэш куда-то в системные папки
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('MPLCONFIGDIR', os.path.join(BASE_DIR, 'matplotlib_cache'))
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

import numpy as np
import sympy as sp
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from laplace_poisson_solver import (
    C, p, phi, parse_center, parse_expr, find_circle_from_equation,
    solve_problem, make_numeric_function
)


class App:
    def __init__(self, root):
        self.root = root
        self.root.title('Решение задачи Лапласа и Пуассона')
        self.area = tk.StringVar(value='ring')
        self.circle_type = tk.StringVar(value='explicit')
        self.last_cond = 'dirichlet'

        self.center_edit = tk.Entry(root)
        self.r1_edit = tk.Entry(root)
        self.r2_edit = tk.Entry(root)
        self.eq_edit = tk.Entry(root)
        self.inner_func_edit = tk.Entry(root, width=36)
        self.outer_func_edit = tk.Entry(root, width=36)
        self.source_edit = tk.Entry(root, width=36)
        self.n_edit = tk.Entry(root)
        self.round_edit = tk.Entry(root)
        self.answer_edit = tk.Text(root, height=5, width=95)

        self.center_edit.insert(0, '0,0')
        self.r1_edit.insert(0, '2')
        self.r2_edit.insert(0, '3')
        self.eq_edit.insert(0, 'x^2+y^2=4')
        self.inner_func_edit.insert(0, 'x^2-2*y^2+y-1')
        self.outer_func_edit.insert(0, '2*x^2+4*y^2+x-25')
        self.source_edit.insert(0, '-6*(x^2-y^2)')
        self.n_edit.insert(0, '4')
        self.round_edit.insert(0, '4')

        self.figure = Figure(figsize=(7, 4.5))
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.init_ui()
        self.bind_text_hotkeys()

    def bind_text_hotkeys(self):
        widgets = [
            self.center_edit, self.r1_edit, self.r2_edit, self.eq_edit,
            self.inner_func_edit, self.outer_func_edit, self.source_edit,
            self.n_edit, self.round_edit, self.answer_edit
        ]
        for widget in widgets:
            widget.bind('<Command-v>', self.paste_text)
            widget.bind('<Control-v>', self.paste_text)
            widget.bind('<Command-c>', self.copy_text)
            widget.bind('<Control-c>', self.copy_text)
            widget.bind('<Command-x>', self.cut_text)
            widget.bind('<Control-x>', self.cut_text)
            widget.bind('<Command-a>', self.select_all)
            widget.bind('<Control-a>', self.select_all)

    def paste_text(self, event):
        try:
            text = self.root.clipboard_get()
            if isinstance(event.widget, tk.Text):
                event.widget.insert(tk.INSERT, text)
            else:
                event.widget.insert(tk.INSERT, text)
        except Exception:
            pass
        return 'break'

    def copy_text(self, event):
        try:
            if isinstance(event.widget, tk.Text):
                text = event.widget.get(tk.SEL_FIRST, tk.SEL_LAST)
            else:
                text = event.widget.selection_get()
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        except Exception:
            pass
        return 'break'

    def cut_text(self, event):
        self.copy_text(event)
        try:
            if isinstance(event.widget, tk.Text):
                event.widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
            else:
                event.widget.delete('sel.first', 'sel.last')
        except Exception:
            pass
        return 'break'

    def select_all(self, event):
        if isinstance(event.widget, tk.Text):
            event.widget.tag_add(tk.SEL, '1.0', tk.END)
            event.widget.mark_set(tk.INSERT, '1.0')
        else:
            event.widget.select_range(0, tk.END)
            event.widget.icursor(tk.END)
        return 'break'

    def init_ui(self):
        tk.Label(self.root, text='Выберите тип задачи').grid(row=0, column=0, columnspan=3)
        tk.Radiobutton(self.root, text='кольцо', variable=self.area, value='ring').grid(row=1, column=0)
        tk.Radiobutton(self.root, text='круг, внутренняя задача', variable=self.area, value='inner').grid(row=1, column=1)
        tk.Radiobutton(self.root, text='круг, внешняя задача', variable=self.area, value='outer').grid(row=1, column=2)

        tk.Label(self.root, text='Параметры окружности заданы:').grid(row=2, column=0, columnspan=3)
        tk.Radiobutton(self.root, text='явно', variable=self.circle_type, value='explicit').grid(row=3, column=0)
        tk.Radiobutton(self.root, text='неявно', variable=self.circle_type, value='implicit').grid(row=3, column=1)

        labels = [
            ('Введите центр окружности', 4, 0), ('Введите радиус внутр. окружности', 4, 1),
            ('Введите функцию на внутр. границе', 4, 2),
            ('Введите функцию неоднородности', 6, 0), ('Введите радиус внеш. окружности', 6, 1),
            ('Введите функцию на внеш. границе', 6, 2),
            ('Неявное уравнение окружности', 8, 0), ('Число гармоник', 8, 1),
            ('Число знаков после запятой', 8, 2)
        ]
        for text, row, col in labels:
            tk.Label(self.root, text=text).grid(row=row, column=col)

        self.center_edit.grid(row=5, column=0)
        self.r1_edit.grid(row=5, column=1)
        self.inner_func_edit.grid(row=5, column=2)
        self.source_edit.grid(row=7, column=0)
        self.r2_edit.grid(row=7, column=1)
        self.outer_func_edit.grid(row=7, column=2)
        self.eq_edit.grid(row=9, column=0)
        self.n_edit.grid(row=9, column=1)
        self.round_edit.grid(row=9, column=2)

        tk.Button(self.root, text='Решение задачи Дирихле', command=lambda: self.calculate('dirichlet')).grid(row=10, column=0)
        tk.Button(self.root, text='Решение задачи Неймана', command=lambda: self.calculate('neumann')).grid(row=10, column=1)
        tk.Button(self.root, text='Показать график', command=self.show_graph).grid(row=10, column=2)
        self.answer_edit.grid(row=11, column=0, columnspan=3)
        self.canvas.get_tk_widget().grid(row=12, column=0, columnspan=3)

    def get_params(self):
        area = self.area.get()
        n = int(self.n_edit.get())
        amount = int(self.round_edit.get())
        if self.circle_type.get() == 'explicit':
            x0, y0 = parse_center(self.center_edit.get())
            r1 = float(self.r1_edit.get())
        else:
            x0, y0, r1 = find_circle_from_equation(self.eq_edit.get())
        r2 = float(self.r2_edit.get()) if area == 'ring' else None
        if r1 <= 0:
            raise ValueError('радиус должен быть положительным')
        if area == 'ring' and r2 <= r1:
            raise ValueError('маленький радиус должен быть меньше большого')
        return (
            area, x0, y0, r1, r2,
            parse_expr(self.inner_func_edit.get()),
            parse_expr(self.outer_func_edit.get()),
            parse_expr(self.source_edit.get()),
            n, amount
        )

    def calculate(self, cond):
        try:
            params = self.get_params()
            ans = solve_problem(params[0], cond, *params[1:])
            self.answer_edit.delete('1.0', tk.END)
            self.answer_edit.insert(tk.END, ans)
            self.last_cond = cond
        except Exception as err:
            messagebox.showerror('Ошибка', str(err))

    def show_graph(self):
        try:
            area, x0, y0, r1, r2, f_inner, f_outer, source, n, amount = self.get_params()
            text = self.answer_edit.get('1.0', tk.END).strip().splitlines()[0].replace('^', '**')
            sol = parse_expr(text)
            if self.last_cond == 'neumann':
                sol = sp.diff(sol, p)
            sol = sol.subs(C, 0)
            sol_func = sp.lambdify((p, phi), sol, 'numpy')
            inner_func = make_numeric_function(self.inner_func_edit.get(), x0, y0)
            outer_func = make_numeric_function(self.outer_func_edit.get(), x0, y0)

            ph = np.linspace(0, 2 * np.pi, 120)
            if area == 'ring':
                rr = np.linspace(r1, r2, 50)
            elif area == 'inner':
                rr = np.linspace(0.001, r1, 50)
            else:
                rr = np.linspace(r1, 3 * r1, 50)
            rr, pp = np.meshgrid(rr, ph)
            xx = x0 + rr * np.cos(pp)
            yy = y0 + rr * np.sin(pp)
            zz = sol_func(rr, pp)

            self.figure.clear()
            ax = self.figure.add_subplot(111, projection='3d')
            ax.plot_surface(xx, yy, zz, alpha=0.75, color='blue')
            z_inner = -inner_func(r1, ph) if self.last_cond == 'neumann' and area in ('ring', 'outer') else inner_func(r1, ph)
            ax.plot(x0 + r1 * np.cos(ph), y0 + r1 * np.sin(ph), z_inner, color='red')
            if area == 'ring':
                ax.plot(x0 + r2 * np.cos(ph), y0 + r2 * np.sin(ph), outer_func(r2, ph), color='green')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_zlabel('du/dp' if self.last_cond == 'neumann' else 'u(x,y)')
            ax.view_init(elev=30, azim=30)
            self.canvas.draw()
        except Exception as err:
            messagebox.showerror('Ошибка графика', str(err))


if __name__ == '__main__':
    root = tk.Tk()
    app = App(root)
    root.mainloop()
