import sympy as sp


p, phi = sp.symbols('p phi', real=True)
x, y = sp.symbols('x y', real=True)
C = sp.symbols('C', real=True)


def parse_expr(text):
    # приводим пользовательский ввод к нормальному sympy-выражению
    text = text.strip()
    if text == '':
        return sp.Integer(0)
    text = text.replace('^', '**')
    local_dict = {
        'x': x, 'y': y, 'p': p, 'phi': phi,
        'C': C,
        'sin': sp.sin, 'cos': sp.cos, 'log': sp.log,
        'pi': sp.pi, 'e': sp.E
    }
    return sp.sympify(text, locals=local_dict)


def parse_center(text):
    # центр вводится как "x,y", тут просто аккуратно это разбираем
    arr = text.replace(' ', '').split(',')
    if len(arr) != 2:
        raise ValueError('центр нужно ввести как два числа через запятую')
    return float(arr[0]), float(arr[1])


def round_float(num, amount):
    num = sp.N(num, amount + 3)
    if abs(float(num)) < 10 ** (-amount):
        return '0'
    return str(round(float(num), amount))


def fmt_num(num, amount):
    num = sp.simplify(num)
    if num == 0:
        return '0'
    if num.has(sp.pi):
        return str(num)
    return round_float(num, amount)


def fmt_expr(expr, amount):
    # чтобы ответ был не совсем страшный и с нормальным количеством знаков
    expr = sp.simplify(expr)
    if expr == 0:
        return '0'
    if len(expr.free_symbols) == 0:
        return fmt_num(expr, amount)
    return str(sp.N(expr, amount + 3)).replace('**', '^')


def polar_expr(expr, x0, y0):
    # самое важное: переходим к полярным координатам относительно центра
    return sp.expand_trig(expr.subs({
        x: x0 + p * sp.cos(phi),
        y: y0 + p * sp.sin(phi)
    }))


def boundary_expr(expr, x0, y0, radius):
    return sp.simplify(polar_expr(expr, x0, y0).subs(p, radius))


def fourier_coeffs(expr, n):
    # раскладываем по Фурье до нужной гармоники, дальше сравниваем коэффициенты
    expr = sp.expand_trig(sp.simplify(expr))
    try:
        # так быстрее для больших степеней типа x^7, иначе интегралы могут долго тупить
        fs = sp.expand(sp.fourier_series(expr, (phi, 0, 2 * sp.pi)).truncate(n + 1))
        a = []
        b = []
        rest = fs
        for k in range(1, n + 1):
            ak = sp.simplify(fs.coeff(sp.cos(k * phi)))
            bk = sp.simplify(fs.coeff(sp.sin(k * phi)))
            a.append(ak)
            b.append(bk)
            rest = sp.expand(rest - ak * sp.cos(k * phi) - bk * sp.sin(k * phi))
        return sp.simplify(rest), a, b
    except Exception:
        a0 = sp.simplify(sp.integrate(expr, (phi, 0, 2 * sp.pi)) / (2 * sp.pi))
        a = []
        b = []
        for k in range(1, n + 1):
            ak = sp.simplify(sp.integrate(expr * sp.cos(k * phi), (phi, 0, 2 * sp.pi)) / sp.pi)
            bk = sp.simplify(sp.integrate(expr * sp.sin(k * phi), (phi, 0, 2 * sp.pi)) / sp.pi)
            a.append(ak)
            b.append(bk)
        return a0, a, b


def find_circle_from_equation(text):
    # неявное задание окружности: x^2+a*x+y^2+b*y=c
    text = text.replace('^', '**').replace(' ', '')
    if '=' not in text:
        raise ValueError('неявное задание должно быть уравнением с =')
    left, right = text.split('=', 1)
    expr = parse_expr(left) - parse_expr(right)
    poly = sp.Poly(sp.expand(expr), x, y)
    if poly.total_degree() != 2:
        raise ValueError('это не уравнение окружности второй степени')
    c_x2 = poly.coeff_monomial(x ** 2)
    c_y2 = poly.coeff_monomial(y ** 2)
    c_xy = poly.coeff_monomial(x * y)
    if c_xy != 0 or c_x2 == 0 or c_y2 == 0 or sp.simplify(c_x2 - c_y2) != 0:
        raise ValueError('уравнение должно иметь вид x^2+a*x+y^2+b*y=c')
    expr = sp.expand(expr / c_x2)
    poly = sp.Poly(expr, x, y)
    a = poly.coeff_monomial(x)
    b = poly.coeff_monomial(y)
    c = poly.coeff_monomial(1)
    x0 = -a / 2
    y0 = -b / 2
    r2 = x0 ** 2 + y0 ** 2 - c
    if r2 <= 0:
        raise ValueError('радиус получился неположительным')
    return float(x0), float(y0), float(sp.sqrt(r2))


def add_term(arr, coeff, term, amount):
    coeff = sp.simplify(coeff)
    if coeff == 0:
        return
    arr.append('(' + fmt_expr(coeff, amount) + ')*' + term)


def make_formula(a0, cos_parts, sin_parts, log_coeff, amount):
    # собираем ответ в строку, чтобы его можно было нормально вывести в поле
    ans = []
    if a0 != 0:
        ans.append(fmt_num(a0, amount))
    if log_coeff != 0:
        add_term(ans, log_coeff, 'log(p)', amount)
    for k, coeff in cos_parts:
        add_term(ans, coeff, 'cos(' + str(k) + '*phi)', amount)
    for k, coeff in sin_parts:
        add_term(ans, coeff, 'sin(' + str(k) + '*phi)', amount)
    if len(ans) == 0:
        return '0'
    return ' + '.join(ans).replace('+ -', '- ')


def laplace_solution(area, cond, r1, r2, f1, f2, n, amount):
    # решение задачи лапласа
    f10, f1a, f1b = fourier_coeffs(f1, n)
    f20, f2a, f2b = fourier_coeffs(f2, n) if f2 is not None else (0, [], [])
    cos_parts = []
    sin_parts = []
    a0 = sp.Integer(0)
    log_coeff = sp.Integer(0)

    if cond == 'dirichlet':
        if area == 'inner':
            a0 = f10
            for k in range(1, n + 1):
                cos_parts.append((k, sp.simplify(f1a[k - 1] / r1 ** k) * p ** k))
                sin_parts.append((k, sp.simplify(f1b[k - 1] / r1 ** k) * p ** k))
        elif area == 'outer':
            a0 = f10
            for k in range(1, n + 1):
                cos_parts.append((k, sp.simplify(f1a[k - 1] * r1 ** k) / p ** k))
                sin_parts.append((k, sp.simplify(f1b[k - 1] * r1 ** k) / p ** k))
        else:
            log_coeff = sp.simplify((f20 - f10) / sp.log(r2 / r1))
            a0 = sp.simplify(f10 - log_coeff * sp.log(r1))
            for k in range(1, n + 1):
                a, b = sp.symbols('a b')
                sol = sp.solve([
                    sp.Eq(a * r1 ** k + b * r1 ** (-k), f1a[k - 1]),
                    sp.Eq(a * r2 ** k + b * r2 ** (-k), f2a[k - 1])
                ], [a, b], dict=True)[0]
                cos_parts.append((k, sol[a] * p ** k + sol[b] / p ** k))
                sol = sp.solve([
                    sp.Eq(a * r1 ** k + b * r1 ** (-k), f1b[k - 1]),
                    sp.Eq(a * r2 ** k + b * r2 ** (-k), f2b[k - 1])
                ], [a, b], dict=True)[0]
                sin_parts.append((k, sol[a] * p ** k + sol[b] / p ** k))
    else:
        # необходимое условие задачи неймана
        if area in ('inner', 'outer') and sp.simplify(f10) != 0:
            raise ValueError('условие существования Неймана не выполнено: интеграл g(phi) от 0 до 2*pi не равен 0')
        if area == 'inner':
            for k in range(1, n + 1):
                cos_parts.append((k, sp.simplify(f1a[k - 1] / (k * r1 ** (k - 1))) * p ** k))
                sin_parts.append((k, sp.simplify(f1b[k - 1] / (k * r1 ** (k - 1))) * p ** k))
        elif area == 'outer':
            # внешний круг: нормаль смотрит в минус по r, поэтому здесь минус
            for k in range(1, n + 1):
                cos_parts.append((k, sp.simplify(-f1a[k - 1] * r1 ** (k + 1) / k) / p ** k))
                sin_parts.append((k, sp.simplify(-f1b[k - 1] * r1 ** (k + 1) / k) / p ** k))
        else:
            # кольцо: на внутренней границе нормаль тоже с минусом
            if sp.simplify(r1 * f10 + r2 * f20) != 0:
                raise ValueError('условие существования Неймана не выполнено: r1*среднее(g1)+r2*среднее(g2) должно быть 0')
            log_coeff = sp.simplify(r2 * f20)
            for k in range(1, n + 1):
                a, b = sp.symbols('a b')
                sol = sp.solve([
                    sp.Eq(-k * (a * r1 ** (k - 1) - b * r1 ** (-k - 1)), f1a[k - 1]),
                    sp.Eq(k * (a * r2 ** (k - 1) - b * r2 ** (-k - 1)), f2a[k - 1])
                ], [a, b], dict=True)[0]
                cos_parts.append((k, sol[a] * p ** k + sol[b] / p ** k))
                sol = sp.solve([
                    sp.Eq(-k * (a * r1 ** (k - 1) - b * r1 ** (-k - 1)), f1b[k - 1]),
                    sp.Eq(k * (a * r2 ** (k - 1) - b * r2 ** (-k - 1)), f2b[k - 1])
                ], [a, b], dict=True)[0]
                sin_parts.append((k, sol[a] * p ** k + sol[b] / p ** k))
    return make_formula(a0, cos_parts, sin_parts, log_coeff, amount)


def poisson_private_solution(f_expr, x0, y0, n, amount):
    # для Пуассона сначала ищем частное решение u_p, потом гармоническое v
    f_pol = polar_expr(f_expr, x0, y0)
    f0, fa, fb = fourier_coeffs(f_pol, n)
    parts = []

    def radial_terms(radial):
        # разрешены не только p^2, p^3, но и отрицательные степени типа
        radial = sp.expand(radial)
        terms = []
        for term in sp.Add.make_args(radial):
            coeff, deg = term.as_coeff_exponent(p)
            if coeff.has(p) or deg.has(p):
                raise ValueError('не получилось найти частное решение: неоднородность должна раскладываться по степеням p')
            if not deg.is_integer:
                raise ValueError('не получилось найти частное решение: степени p должны быть целыми')
            terms.append((int(deg), coeff))
        return terms

    def handle_radial(radial, k, trig_text):
        # формула: Delta(p^m*cos(kphi)) = (m^2-k^2)*p^(m-2)*cos(kphi)
        for deg, coeff in radial_terms(radial):
            m = deg + 2
            den = m ** 2 - k ** 2
            if den == 0:
                # резонанс: обычная степень не подходит, поэтому нужен log(p)
                if k == 0 and m == 0:
                    part = coeff * sp.log(p) ** 2 / 2
                else:
                    part = coeff * p ** m * sp.log(p) / (2 * m)
            else:
                part = coeff * p ** m / den
            if k == 0:
                parts.append(part)
            else:
                parts.append(part * trig_text)

    handle_radial(f0, 0, 1)
    for k in range(1, n + 1):
        handle_radial(fa[k - 1], k, sp.cos(k * phi))
        handle_radial(fb[k - 1], k, sp.sin(k * phi))
    up = sp.simplify(sum(parts))
    return up, str(sp.N(up, amount + 3)).replace('**', '^')


def bounded_at_infinity(expr):
    # для внешней области не хотим растущее частное решение
    expr = sp.expand(expr)
    for term in sp.Add.make_args(expr):
        powers = term.as_powers_dict()
        p_power = sp.sympify(powers.get(p, 0))
        log_power = sp.sympify(powers.get(sp.log(p), 0))
        if p_power.has(p) or log_power.has(p):
            return False
        if p_power > 0:
            return False
        if p_power == 0 and log_power > 0:
            return False
    return True


def check_poisson_neumann_condition(area, x0, y0, r1, r2, g1, g2, source):
    # условие существования для Пуассона + Неймана. интеграл по границе = интеграл по области
    f_pol = polar_expr(source, x0, y0)
    g10 = sp.simplify(sp.integrate(g1, (phi, 0, 2 * sp.pi)) / (2 * sp.pi))
    if area == 'inner':
        left = 2 * sp.pi * r1 * g10
        right = sp.integrate(sp.integrate(f_pol * p, (phi, 0, 2 * sp.pi)), (p, 0, r1))
    elif area == 'ring':
        g20 = sp.simplify(sp.integrate(g2, (phi, 0, 2 * sp.pi)) / (2 * sp.pi))
        left = 2 * sp.pi * (r1 * g10 + r2 * g20)
        right = sp.integrate(sp.integrate(f_pol * p, (phi, 0, 2 * sp.pi)), (p, r1, r2))
    else:
        return
    if sp.simplify(left - right) != 0:
        raise ValueError('условие существования Неймана для Пуассона не выполнено: интеграл g по границе не равен интегралу f по области')


def normal_derivative_at(up, radius, normal_sign):
    # normal_sign нужен из-за внутренней границы кольца и внешней задачи
    return sp.simplify(normal_sign * sp.diff(up, p).subs(p, radius))


def solve_problem(area, cond, x0, y0, r1, r2, f_inner, f_outer, source, n, amount):
    # сюда GUI передает все данные, отсюда получает строку ответа
    inner = boundary_expr(f_inner, x0, y0, r1)
    outer = boundary_expr(f_outer, x0, y0, r2) if area == 'ring' else None
    up_text = ''
    g_new_text = ''

    if cond == 'neumann' and source == 0 and area == 'outer':
        inner = sp.simplify(-inner)

    if source != 0:
        if cond == 'neumann':
            check_poisson_neumann_condition(area, x0, y0, r1, r2, inner, outer, source)
        up, up_text = poisson_private_solution(source, x0, y0, n, amount)
        if area == 'outer' and not bounded_at_infinity(up):
            raise ValueError('для внешней задачи Пуассона с этой неоднородностью ограниченное решение на бесконечности не строится')
        if cond == 'dirichlet':
            inner = sp.simplify(inner - up.subs(p, r1))
            if area == 'ring':
                outer = sp.simplify(outer - up.subs(p, r2))
        else:
            # критичный момент: для v условие не g, а g - du_p/dn
            if area == 'ring':
                up_dn_inner = normal_derivative_at(up, r1, -1)
                up_dn_outer = normal_derivative_at(up, r2, 1)
                inner = sp.simplify(inner - up_dn_inner)
                outer = sp.simplify(outer - up_dn_outer)
                g_new_text = 'условие для v на r1: ' + fmt_expr(inner, amount) \
                             + '\nусловие для v на r2: ' + fmt_expr(outer, amount)
            elif area == 'outer':
                up_dn = normal_derivative_at(up, r1, -1)
                inner = sp.simplify(-(inner - up_dn))
                g_new_text = 'условие для v по du/dr: ' + fmt_expr(inner, amount)
            else:
                up_dn = normal_derivative_at(up, r1, 1)
                inner = sp.simplify(inner - up_dn)
                g_new_text = 'условие для v: ' + fmt_expr(inner, amount)

    if area != 'ring':
        r2 = None
    v_text = laplace_solution(area, cond, r1, r2, inner, outer, n, amount)
    if cond == 'neumann':
        if v_text == '0':
            v_text = 'C'
        else:
            v_text = v_text + ' + C'
    if source == 0:
        return v_text
    extra_text = '\n\nчастное решение: ' + up_text
    if cond == 'neumann' and g_new_text != '':
        extra_text += '\n' + g_new_text
    return v_text + ' + (' + up_text + ')' + extra_text


def make_numeric_function(text, x0, y0):
    expr = parse_expr(text)
    expr = polar_expr(expr, x0, y0)
    return sp.lambdify((p, phi), expr, 'numpy')
