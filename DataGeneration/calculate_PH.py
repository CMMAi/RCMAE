import numpy as np
import math
import os
import generate_xlsx_e2k
import json


def PH_calculation(
    tar_dir: str,
    e2k_file_path: str,
    out_column_size_file,
    inn_column_size_file,
    x_beam_size_file,
    y_beam_size_file,
    load_per_unit_area,
):
    # extract file to dict
    if os.path.exists(out_column_size_file) == False:
        raise Exception("no out_column_size file!")

    else:
        with open(out_column_size_file, newline="") as jsonfile:
            out_column_size = json.load(jsonfile)

    if os.path.exists(inn_column_size_file) == False:
        raise Exception("no inn_column_size file!")

    else:
        with open(inn_column_size_file, newline="") as jsonfile:
            inn_column_size = json.load(jsonfile)

    if os.path.exists(x_beam_size_file) == False:
        raise Exception("no x_beam_size file!")

    else:
        with open(x_beam_size_file, newline="") as jsonfile:
            x_beam_size = json.load(jsonfile)

    if os.path.exists(y_beam_size_file) == False:
        raise Exception("no y_beam_size file!")

    else:
        with open(y_beam_size_file, newline="") as jsonfile:
            y_beam_size = json.load(jsonfile)
    # read e2k file
    if os.path.exists(e2k_file_path) == False:
        raise Exception("no such ETABS file!")

    e2k_file = open(e2k_file_path, "r", encoding="utf-8", errors="ignore").readlines()
    z_grid_space = {}
    x_grid = []
    y_grid = []
    z_grid = []
    materials = {}
    frame_sec = {}
    col_con_sec = {}
    beam_con_sec = {}
    points = {}
    beam_length = {}
    beam_lines = {}
    column_lines = {}
    beam_assigns = []
    column_assigns = []
    accumulated_height = 0

    for line in e2k_file:
        contents = line.split()
        if len(contents) == 0:
            continue  # skip blank lines
        #   check if the units are kgf, cm, c
        if contents[0] == "UNITS":
            assert (
                contents[1] == '"KGF"'
                and contents[2] == '"CM"'
                and contents[3] == '"C"'
            ), "The e2k has wrong units. PLZ change it through etabs first!"
        # extract z grid data for regular moment frame
        elif contents[0] == "STORY":
            story_name = contents[1].replace('"', "")
            height = float(contents[3])
            z_grid_space[story_name] = height
            accumulated_height += height
            z_grid += [accumulated_height]
            z_grid.sort
        # extract x grid data for regular moment frame
        elif contents[0] == "GRID" and contents[5] == '"X"':
            x_grid_name = contents[3].replace('"', "")
            x_loc = float(contents[7])
            x_grid += [x_loc]
            x_grid.sort
        # extract y grid data for regular moment frame
        elif contents[0] == "GRID" and contents[5] == '"Y"':
            y_grid_name = contents[3].replace('"', "")
            y_loc = float(contents[7])
            y_grid += [y_loc]
            y_grid.sort
        # extract materials with its name and fc'
        elif contents[0] == "MATERIAL" and contents[2] == "FC":
            material_name = contents[1].replace('"', "")
            fc = contents[3]
            materials[material_name] = fc
        elif contents[0] == "MATERIAL" and contents[2] == "FY":
            material_name = contents[1].replace('"', "")
            fy = contents[3]
            materials[material_name] = fy
        elif contents[0] == "FRAMESECTION":
            section_name = contents[1].replace('"', "")
            if contents[2] == "MATERIAL":
                sec_mat = contents[3].replace('"', "")
                fc = materials[sec_mat]
                d = contents[8]
                b = contents[10]
                frame_sec[section_name] = [d, b, fc]
        elif contents[0] == "CONCRETESECTION":
            section_name = contents[1].replace('"', "")
            if contents[7] == '"Column"':
                d = frame_sec[section_name][0]
                b = frame_sec[section_name][1]
                fc = frame_sec[section_name][2]
                l_mat = contents[3].replace('"', "")
                t_mat = contents[5].replace('"', "")
                fyl = materials[l_mat]
                fyt = materials[t_mat]
                l_num_2 = contents[9].replace('"', "").split("-")[1]
                l_num_3 = contents[9].replace('"', "").split("-")[2]
                t_num_2 = contents[25]
                t_num_3 = contents[23]
                l_rebar_area = contents[17]
                l_rebar_R = 2 * (float(l_rebar_area) / np.pi) ** (1 / 2)
                t_rebar_area = contents[19]
                t_rebar_R = 2 * (float(t_rebar_area) / np.pi) ** (1 / 2)
                t_spacing = contents[21]
                cover = contents[15]

                col_con_sec[section_name] = [
                    fc,
                    fyl,
                    fyt,
                    cover,
                    t_rebar_R,
                    t_spacing,
                    t_num_3,
                    t_rebar_R,
                    t_spacing,
                    t_num_2,
                    l_num_2,
                    l_num_3,
                    d,
                    b,
                    l_rebar_R,
                ]

            elif contents[7] == '"Beam"':
                d = frame_sec[section_name][0]
                b = frame_sec[section_name][1]
                fc = frame_sec[section_name][2]
                l_mat = contents[3].replace('"', "")
                t_mat = contents[5].replace('"', "")
                fyl = materials[l_mat]
                fyt = materials[t_mat]
                cover = contents[9]
                hoop = 4
                spacing = 10
                num_hoop = 3

                bot_rebar_num = 5
                top_rebar_num = 2 * bot_rebar_num  # must be even
                l_top_rebar_area = float(contents[13]) / top_rebar_num
                l_top_rebar_R = 2 * (float(l_top_rebar_area) / np.pi) ** (1 / 2)
                l_bot_rebar_area = float(contents[15]) / bot_rebar_num
                l_bot_rebar_R = 2 * (float(l_bot_rebar_area) / np.pi) ** (1 / 2)

                beam_con_sec[section_name] = [
                    fc,
                    fyl,
                    fyt,
                    cover,
                    hoop,
                    spacing,
                    num_hoop,
                    d,
                    b,
                    top_rebar_num,
                    bot_rebar_num,
                    l_top_rebar_R,
                    l_bot_rebar_R,
                ]

        elif contents[0] == "POINT":
            point_name = contents[1].replace('"', "")
            x = contents[2]
            y = contents[3]
            points[point_name] = [x, y]

        elif contents[0] == "LINE":
            line_name = contents[1].replace('"', "")
            if contents[2] == "BEAM":
                point1 = contents[3].replace('"', "")
                point2 = contents[4].replace('"', "")
                x1 = float(points[point1][0])
                x2 = float(points[point2][0])
                y1 = float(points[point1][1])
                y2 = float(points[point2][1])
                length = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** (1 / 2)
                beam_length[line_name] = length
                beam_lines[line_name] = [point1, point2]
            elif contents[2] == "COLUMN":
                point1 = contents[3].replace('"', "")
                point2 = contents[4].replace('"', "")
                x1 = float(points[point1][0])
                x2 = float(points[point2][0])
                y1 = float(points[point1][1])
                y2 = float(points[point2][1])
                length = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** (1 / 2)
                column_lines[line_name] = point1
        elif contents[0] == "LINEASSIGN":
            line_name = contents[1].replace('"', "")
            floor = contents[2].replace('"', "")
            section = contents[4].replace('"', "")
            if "B" in line_name:
                beam_assigns += [[line_name, floor, section]]
            elif "C" in line_name:
                floor = str(int(floor.replace("F", "")) - 1) + "F"
                column_assigns += [[line_name, floor, section]]

    # calculate Tributary area load for each column line
    dead_loads = {}
    dead_load_accumulated = [0 for i in range(len(column_lines.keys()))]
    for floor in range(len(z_grid), 0, -1):
        story_name = str(floor) + "F"

        dead_loads[story_name] = [0 for i in range(len(column_lines.keys()))]
        for col_label in column_lines.keys():
            col_num = int(col_label.replace("C", "")) - 1
            point = column_lines[col_label]
            x = points[point][0]
            y = points[point][1]
            for x_num in range(len(x_grid)):
                if int(x) == int(x_grid[x_num]):
                    x_span = x_num
            for y_num in range(len(y_grid)):
                if int(y) == int(y_grid[y_num]):
                    y_span = y_num
            one_floor_load = generate_xlsx_e2k.tributary_area_load(
                x_span,
                y_span,
                x_grid,
                y_grid,
                z_grid,
                load_per_unit_area,
                story_name,
                x_beam_size,
                y_beam_size,
                out_column_size,
                inn_column_size,
            )
            acc_load = dead_load_accumulated[col_num]
            acc_load += one_floor_load
            dead_load_accumulated[col_num] = acc_load
            dead_loads[story_name][col_num] = acc_load

    # start calculating plastic hinges' parameters
    # column
    hinges_properties = {}
    tag = 3  # hinge tag starts from 3
    for column_list in column_assigns:

        label = column_list[0]
        col_num = int(label.replace("C", "")) - 1
        story_name = column_list[1]
        story = int(story_name.replace("F", ""))
        section = column_list[2]
        upper_floor_name = str(int(story_name.replace("F", "")) + 1) + "F"
        h = z_grid_space[upper_floor_name]
        hn3 = generate_xlsx_e2k.get_clear_col_length(
            label, story_name, h, column_lines, beam_lines, beam_assigns, beam_con_sec
        )
        hn2 = generate_xlsx_e2k.get_clear_col_length(
            label, story_name, h, column_lines, beam_lines, beam_assigns, beam_con_sec
        )
        hn = min(hn2, hn3)

        fc = int(col_con_sec[section][0])
        fyl = int(col_con_sec[section][1])
        fyt = fyl
        cover = float(col_con_sec[section][3])
        l_num_2 = int(col_con_sec[section][10])
        l_num_3 = int(col_con_sec[section][11])
        d = float(col_con_sec[section][12])
        b = float(col_con_sec[section][13])
        l_rebar_R = float(col_con_sec[section][14])
        dead_load = dead_loads[upper_floor_name][col_num]
        Pn = dead_load

        # total longitudial rebar area/ section area *100 (unit in percent)
        r_ratio = (
            ((l_rebar_R / 2) ** 2)
            * (np.pi)
            * (2 * (l_num_2 - 1) + 2 * (l_num_3 - 1))
            * 100
        ) / (b * d)

        Mn = sq_col_Mn(b, fc, fyl, r_ratio, Pn)
        My = sq_col_My(b, fc, fyl, r_ratio, Pn)

        # My/Mn<=0.75
        if My > Mn * 0.75:
            My = 0.75 * Mn

        c_column, d_column, e_column = sq_col_curve_parameters(
            Mn, My, hn, b, fyt, fc, r_ratio, Pn
        )

        hinge_name = story_name + label

        hinges_properties[hinge_name] = [tag, Mn, My, c_column, d_column, e_column]
        tag += 1
    # beam
    for beam_list in beam_assigns:
        label = beam_list[0]
        story_name = beam_list[1]
        section = beam_list[2]

        l = generate_xlsx_e2k.get_clear_beam_length(
            section,
            beam_assigns,
            column_assigns,
            beam_lines,
            column_lines,
            col_con_sec,
            beam_length,
        )
        fc = int(beam_con_sec[section][0])
        fyl = int(beam_con_sec[section][1])
        fyt = int(beam_con_sec[section][2])
        cover = float(beam_con_sec[section][3])
        hoop = float(beam_con_sec[section][4])
        spacing = int(beam_con_sec[section][5])
        num_hoop = int(beam_con_sec[section][6])
        top_num = int(beam_con_sec[section][9])
        bot_num = int(beam_con_sec[section][10])
        d = float(beam_con_sec[section][7])
        b = float(beam_con_sec[section][8])
        top_rebar_R = float(beam_con_sec[section][11])
        bot_rebar_R = float(beam_con_sec[section][12])

        d_top = cover + 1.27 + top_rebar_R / 2 + 5  # 1.27 is the diameter of the #4 stirrup
        d_bot = (
            d - cover - 1.27 - bot_rebar_R / 2
        )  # 5 is the space between top 2 rows of rebars

        # total top rebar area/ section area (no unit)
        top_r_ratio = (
            ((top_rebar_R / 2) ** 2) * (np.pi) * (top_num) / (b * d_bot)
        )  # 2 rows for top rebar
        bot_r_ratio = (
            ((bot_rebar_R / 2) ** 2) * (np.pi) * (bot_num) / (b * d_bot)
        )  # 1 rows for bottom rebar

        Mn_pos = beam_Mn(b, d_top, d_bot, fc, fyl, top_r_ratio, bot_r_ratio)

        # Mn_neg upside down of Mn_pos
        d_top_neg = d - d_bot  # 1.27 is the diameter of the #4 stirrup
        d_bot_neg = d - d_top + 5 / 2  # 5 is the space between top 2 rows of rebars

        # total top rebar area/ section area (no unit)
        bot_r_ratio_neg = (
            ((top_rebar_R / 2) ** 2) * (np.pi) * (top_num) / (b * d_bot_neg)
        )  # 2 rows for top rebar
        top_r_ratio_neg = (
            ((bot_rebar_R / 2) ** 2) * (np.pi) * (bot_num) / (b * d_bot_neg)
        )  # 1 rows for bottom rebar

        Mn_neg = beam_Mn(
            b, d_top_neg, d_bot_neg, fc, fyl, top_r_ratio_neg, bot_r_ratio_neg
        )

        a_beam, b_beam, c_beam = beam_curve_parameters(
            Mn_pos, Mn_neg, l, b, d_bot, d_top, fc, fyl, top_r_ratio, bot_r_ratio, d
        )

        hinge_name = story_name + label

        hinges_properties[hinge_name] = [tag, Mn_pos, Mn_neg, a_beam, b_beam, c_beam]
        tag += 1

    # export the dictionary to a text file
    Structure_folder = tar_dir + "/Structure"
    if os.path.exists(Structure_folder) == False:
        os.mkdir(Structure_folder)
    hinge_file_path = Structure_folder + "/hinges_properties.txt"
    with open(hinge_file_path, "w") as f:
        f.write(json.dumps(hinges_properties))


def beam_Mn(
    bc: float,
    d_top: float,
    d_bot: float,
    fc: int,
    fy: int,
    top_r_ratio: float,
    bot_r_ratio: float,
):
    """

    bc : beam width (cm)
    d_top : d'(cm)
    d_bot : d(cm)
    fc : fc'(kgf/cm2)
    fy : fy (kgf/cm2)
    top_r_ratio : p'()[ dont use unit %]
    bot_r_ratio : p()[ dont use unit %]


    """

    beta1 = get_beta1(fc)
    r_ratio_b = 0.85 * (fc / fy) * beta1 * 6120 / (6120 + fy)

    fsb = 6120 - (6120 + fy) * d_top / d_bot
    if fsb >= fy:
        fsb = fy

    r_ratio_b_balanced = r_ratio_b + top_r_ratio * fsb / fy

    As_top = bc * d_bot * top_r_ratio
    As_bot = bc * d_bot * bot_r_ratio

    if bot_r_ratio > r_ratio_b_balanced:  # ultimate state: tension reinforcement not yielded

        a = 0.85 * fc * beta1 * bc
        b = As_top * fy - As_top * 0.85 * fc + As_bot * 6120
        c = -1 * As_bot * 6120 * d_bot
        x1 = 1 / (2 * (a)) * (-1 * (b) + (b * b - 4 * a * c) ** (1 / 2))
        x2 = 1 / (2 * (a)) * (-1 * (b) - (b * b - 4 * a * c) ** (1 / 2))
        if x1 < 0:
            raise Exception("x calculation error!")
        else:
            x = x1

        fs_top = 6120 * (x - d_top) / x

        # check whether fs' has yielded; if not, recompute X
        if fs_top <= fy:
            a = 0.85 * fc * beta1 * bc
            b = As_top * fs_top - As_top * 0.85 * fc + As_bot * 6120
            c = -1 * As_bot * 6120 * d_bot - 1 * As_top * 6210 * d_top
            x1 = 1 / (2 * (a)) * (-1 * (b) + (b * b - 4 * a * c) ** (1 / 2))
            x2 = 1 / (2 * (a)) * (-1 * (b) - (b * b - 4 * a * c) ** (1 / 2))
            if x1 < 0:
                raise Exception("x calculation error!")
            else:
                x = x1

        Cc = 0.85 * fc * beta1 * x * bc
        Cs = As_top * (fy - 0.85 * fc)
        Mn = Cc * (d_bot - beta1 * x / 2) + Cs * (d_bot - d_top)
    # ultimate state: tension reinforcement yielded
    else:
        r_ratio_sy_balanced = (
            0.85 * fc / fy * beta1 * 6120 / (6120 - fy) * d_top / d_bot + top_r_ratio
        )
        # ultimate state: compression reinforcement yielded
        if bot_r_ratio >= r_ratio_sy_balanced:
            x = (As_bot * fy - As_top * (fy - 0.85 * fc)) / (0.85 * fc * beta1 * bc)
            Cc = 0.85 * fc * beta1 * x * bc
            Cs = As_top * (fy - 0.85 * fc)
            Mn = Cc * (d_bot - beta1 * x / 2) + Cs * (d_bot - d_top)

        # ultimate state: compression reinforcement not yielded
        else:
            a = 0.85 * fc * beta1 * bc
            b = As_top * 6120 - As_top * 0.85 * fc - As_bot * fy
            c = -1 * As_top * 6120 * d_top
            x1 = 1 / (2 * (a)) * (-1 * (b) + (b * b - 4 * a * c) ** (1 / 2))
            x2 = 1 / (2 * (a)) * (-1 * (b) - (b * b - 4 * a * c) ** (1 / 2))
            # print('x1,x2')
            # print(x1,x2)
            if x1 < 0:
                raise Exception("x calculation error!")
            else:
                x = x1

            Cc = 0.85 * fc * beta1 * x * bc
            Cs = As_top * (6120 * (x - d_top) / x - 0.85 * fc)
            Mn = Cc * (d_bot - beta1 * x / 2) + Cs * (d_bot - d_top)
    # print(fsb, r_ratio_b_balanced, r_ratio_sy_balanced,x,Cc,Cs,beta1)
    return Mn


def beam_curve_parameters(
    Mn_pos: float,
    Mn_neg: float,
    Lc: float,
    bc: float,
    d_bot: float,
    d_top: float,
    fc: int,
    fy: int,
    top_r_ratio: float,
    bot_r_ratio: float,
    h: float,
):

    beta1 = get_beta1(fc)
    r_ratio_b = 0.85 * (fc / fy) * beta1 * 6120 / (6120 + fy)

    fsb = 6120 - (6120 + fy) * d_top / d_bot
    if fsb >= fy:
        fsb = fy
    r_ratio_b_balanced = r_ratio_b + top_r_ratio * fsb / fy

    r_ratio_division = (bot_r_ratio - top_r_ratio) / r_ratio_b_balanced

    d = 0.8 * h
    Mn_division = (Mn_pos + Mn_neg) / Lc / 0.27 / bc / d / ((fc) ** (1 / 2))

    c = 0.2
    if r_ratio_division <= 0:
        if Mn_division <= 3:
            a = 0.025
            b = 0.05
        elif Mn_division >= 6:
            a = 0.02
            b = 0.04
        else:
            a = 0.02 + (0.025 - 0.02) / (6 - 3) * (6 - Mn_division)
            b = 0.04 + (0.05 - 0.04) / (6 - 3) * (6 - Mn_division)
    elif r_ratio_division >= 0.5:
        if Mn_division <= 3:
            a = 0.02
            b = 0.03
        elif Mn_division >= 6:
            a = 0.015
            b = 0.02
        else:
            a = 0.015 + (0.02 - 0.015) / (6 - 3) * (6 - Mn_division)
            b = 0.02 + (0.03 - 0.02) / (6 - 3) * (6 - Mn_division)
    else:
        if Mn_division <= 3:
            a = 0.02 + (0.025 - 0.02) / (0.5 - 0) * (0.5 - r_ratio_division)
            b = 0.03 + (0.05 - 0.03) / (0.5 - 0) * (0.5 - r_ratio_division)
        elif Mn_division >= 6:
            a = 0.015 + (0.02 - 0.015) / (0.5 - 0) * (0.5 - r_ratio_division)
            b = 0.02 + (0.04 - 0.02) / (0.5 - 0) * (0.5 - r_ratio_division)
        else:
            a1 = 0.02 + (0.025 - 0.02) / (0.5 - 0) * (0.5 - r_ratio_division)
            b1 = 0.03 + (0.05 - 0.03) / (0.5 - 0) * (0.5 - r_ratio_division)
            a2 = 0.015 + (0.02 - 0.015) / (0.5 - 0) * (0.5 - r_ratio_division)
            b2 = 0.02 + (0.04 - 0.02) / (0.5 - 0) * (0.5 - r_ratio_division)

            a = a2 + (a1 - a2) / (6 - 3) * (6 - Mn_division)
            b = b2 + (b1 - b2) / (6 - 3) * (6 - Mn_division)

    return a, b, c


def sq_col_Mn(bc: int, fc: int, fy: int, r_ratio: float, Pn: float):
    """
    column must be square section
    bc (cm) : width and depth of the column
    fc (kgf/cm2) : fc'
    fy (kgf/cm2) : fy
    r_ratio (%) : reinforcement ratio in percent
    Pn (kgf) : axial load of column
    """

    beta1 = get_beta1(fc)
    num, single_r_area = decide_column_rebar_num_and_area(bc, r_ratio)
    cover = 4
    single_r_d = (single_r_area / np.pi) ** (1 / 2) * 2
    d1 = (
        bc - cover - single_r_d / 2 - 1.2701159
    )  # 1.2701159cm is the diameter of #4 rebar which is used for confinement
    strainy = fy / (2.04 * (10**6))
    # calculate xb, pb, eb, Mb first
    xb = 6120 / (6120 + fy) * d1
    Cc = 0.85 * fc * beta1 * bc * xb

    Pb = 0
    A = 0
    Pb += Cc
    A += Cc * (d1 - beta1 * xb / 2)
    for i in range(num):
        # assume the bottom row of rebar is yielded
        if i == 0:
            As = num * single_r_area
            T1 = As * fy
            Pb += -1 * T1

        else:
            if i == (num - 1):
                As = num * single_r_area
            else:
                As = 2 * single_r_area
            d = (
                bc
                - cover
                - 1.2701159
                - single_r_d / 2
                - (bc - 2 * cover - 1.2701159 * 2 - single_r_d) / (num - 1) * (i)
            )
            strain = 0.003 * (d - xb) / xb
            # T and do yield
            if strain >= strainy:
                T = As * fy
                Pb += -1 * T
                A += -1 * T * (d1 - d)
            # T and do not yield
            elif strain < strainy and strain >= 0:
                T = As * 2.04 * (10**6) * strain
                Pb += -1 * T
                A += -1 * T * (d1 - d)
            # Cs and do not yield
            elif strain < 0 and strain > (-strainy):
                Cs = As * (2.04 * (10**6) * abs(strain) - 0.85 * fc)
                Pb += Cs
                A += Cs * (d1 - d)
            # Cs and do yield
            elif strain <= (-strainy):
                Cs = As * (fy - 0.85 * fc)
                Pb += Cs
                A += Cs * (d1 - d)
    d2 = bc / 2 - cover - 1.2701159 - single_r_d / 2
    eb = A / Pb - d2
    Mb = Pb * eb

    # calculate Mn with Pn = Cc+Cs-T
    x0 = xb
    keep_doing = True
    while keep_doing == True:
        sigma_As_T_yielded = 0
        sigma_As_d_T_not_yielded = 0
        sigma_As_T_not_yielded = 0
        sigma_As_Cs_yielded = 0
        sigma_As_d_Cs_not_yielded = 0
        sigma_As_Cs_not_yielded = 0
        A = 0
        #  1.  calculate x1 first
        # the bottom row of rebar must not be yielded when Pn>Pb
        if Pn > Pb:
            for i in range(num):
                # the bottom row of rebar
                if i == 0:
                    As = num * single_r_area
                    d = bc - cover - 1.2701159 - single_r_d / 2
                    sigma_As_d_T_not_yielded += As * d
                    sigma_As_T_not_yielded += As
                else:
                    if i == (num - 1):
                        As = num * single_r_area
                    else:
                        As = 2 * single_r_area
                    d = (
                        bc
                        - cover
                        - 1.2701159
                        - single_r_d / 2
                        - (bc - 2 * cover - 1.2701159 * 2 - single_r_d)
                        / (num - 1)
                        * (i)
                    )
                    # use former x0 to decide whether T or Cs and yielded or not
                    strain = 0.003 * (d - x0) / x0
                    # T and must not yield
                    if strain >= 0:
                        sigma_As_d_T_not_yielded += As * d
                        sigma_As_T_not_yielded += As
                    # Cs and do not yield
                    elif strain < 0 and strain > (-strainy):
                        sigma_As_d_Cs_not_yielded += As * d
                        sigma_As_Cs_not_yielded += As
                    # Cs and do yield
                    elif strain <= (-strainy):
                        sigma_As_Cs_yielded += As

            x1 = get_column_x_Mn(
                fy,
                fc,
                beta1,
                bc,
                Pn,
                sigma_As_T_yielded,
                sigma_As_d_T_not_yielded,
                sigma_As_T_not_yielded,
                sigma_As_Cs_yielded,
                sigma_As_d_Cs_not_yielded,
                sigma_As_Cs_not_yielded,
            )
            # 2. test if yielding and T Cs condition is still the same between x0 and x1
            #    if not every row the same then keep doing, else stop doing
            keep_doing = False
            for i in range(num):
                # the bottom row of rebar
                if i == 0:
                    continue
                else:
                    d = (
                        bc
                        - cover
                        - 1.2701159
                        - single_r_d / 2
                        - (bc - 2 * cover - 1.2701159 * 2 - single_r_d)
                        / (num - 1)
                        * (i)
                    )
                    # use former x0 to decide whether T or Cs and yielded or not
                    strain0 = 0.003 * (d - x0) / x0
                    strain1 = 0.003 * (d - x1) / x1
                    # T and must not yield
                    if strain0 >= 0:
                        if strain1 < 0:
                            keep_doing = True
                    # Cs and do not yield
                    elif strain0 < 0 and strain0 > (-strainy):
                        if strain1 >= 0 or strain1 <= (-strainy):
                            keep_doing = True
                    # Cs and do yield
                    elif strain0 <= (-strainy):
                        if strain1 > (-strainy):
                            keep_doing = True
            x0 = x1
            # 3.  calculate Mn
            A2 = 0
            P_cal = 0
            Cc = 0.85 * fc * beta1 * x1 * bc
            A2 += Cc * (d1 - beta1 * x1 / 2)
            P_cal += Cc
            for i in range(num):
                # assume the bottom row of rebar is not yielded
                if i == 0:
                    As = num * single_r_area
                    T1 = As * 6120 * (d1 - x1) / x1
                    P_cal += -1 * T1
                    continue
                else:
                    if i == (num - 1):
                        As = num * single_r_area
                    else:
                        As = 2 * single_r_area
                    d = (
                        bc
                        - cover
                        - 1.2701159
                        - single_r_d / 2
                        - (bc - 2 * cover - 1.2701159 * 2 - single_r_d)
                        / (num - 1)
                        * (i)
                    )
                    strain = 0.003 * (d - x1) / x1
                    # T and do yield
                    if strain >= strainy:
                        T = As * fy
                        A2 += -1 * T * (d1 - d)
                        P_cal += -1 * T
                    # T and do not yield
                    elif strain < strainy and strain >= 0:
                        T = As * 2.04 * (10**6) * strain
                        A2 += -1 * T * (d1 - d)
                        P_cal += -1 * T
                    # Cs and do not yield
                    elif strain < 0 and strain > (-strainy):
                        Cs = As * (2.04 * (10**6) * abs(strain) - 0.85 * fc)
                        A2 += Cs * (d1 - d)
                        P_cal += 1 * Cs
                    # Cs and do yield
                    elif strain <= (-strainy):
                        Cs = As * (fy - 0.85 * fc)
                        A2 += Cs * (d1 - d)
                        P_cal += 1 * Cs
            d2 = bc / 2 - cover - 1.2701159 - single_r_d / 2
            e = A2 / P_cal - d2
            Mn = P_cal * e
            # print('X, Pn, P_cal, e, Mn')
            # print(x1, Pn, P_cal, e, Mn)

        elif Pn == Pb:
            Mn = Mb
        # the bottom row of rebar must be yielded when Pn<Pb
        elif Pn < Pb:
            for i in range(num):
                # the bottom row of rebar
                if i == 0:
                    As = num * single_r_area
                    d = bc - cover - 1.2701159 - single_r_d / 2
                    sigma_As_T_yielded += As
                else:
                    if i == (num - 1):
                        As = num * single_r_area
                    else:
                        As = 2 * single_r_area
                    d = (
                        bc
                        - cover
                        - 1.2701159
                        - single_r_d / 2
                        - (bc - 2 * cover - 1.2701159 * 2 - single_r_d)
                        / (num - 1)
                        * (i)
                    )
                    # use former x0 to decide whether T or Cs and yielded or not
                    strain = 0.003 * (d - x0) / x0
                    # T and do yield
                    if strain >= strainy:
                        sigma_As_T_yielded += As
                    # T and do not yield
                    elif strain >= 0 and strain < strainy:
                        sigma_As_d_T_not_yielded += As * d
                        sigma_As_T_not_yielded += As
                    # Cs and do not yield
                    elif strain < 0 and strain > (-strainy):
                        sigma_As_d_Cs_not_yielded += As * d
                        sigma_As_Cs_not_yielded += As
                    # Cs and do yield
                    elif strain <= (-strainy):
                        sigma_As_Cs_yielded += As

            x1 = get_column_x_Mn(
                fy,
                fc,
                beta1,
                bc,
                Pn,
                sigma_As_T_yielded,
                sigma_As_d_T_not_yielded,
                sigma_As_T_not_yielded,
                sigma_As_Cs_yielded,
                sigma_As_d_Cs_not_yielded,
                sigma_As_Cs_not_yielded,
            )
            # 2. test if yielding and T Cs condition is still the same between x0 and x1
            #    if not every row the same then keep doing, else stop doing

            keep_doing = False
            for i in range(num):
                # the bottom row of rebar
                if i == 0:
                    continue
                else:
                    d = (
                        bc
                        - cover
                        - 1.2701159
                        - single_r_d / 2
                        - (bc - 2 * cover - 1.2701159 * 2 - single_r_d)
                        / (num - 1)
                        * (i)
                    )
                    # use former x0 to decide whether T or Cs and yielded or not
                    strain0 = 0.003 * (d - x0) / x0
                    strain1 = 0.003 * (d - x1) / x1
                    # T and do yield
                    if strain0 >= strainy:
                        if strain1 < strainy:
                            keep_doing = True
                    # T and do not yield
                    elif strain0 >= 0 and strain0 < strainy:
                        if strain1 < 0 or strain1 >= strainy:
                            keep_doing = True
                    # Cs and do not yield
                    elif strain0 < 0 and strain0 > (-strainy):
                        if strain1 >= 0 or strain1 <= (-strainy):
                            keep_doing = True
                    # Cs and do yield
                    elif strain0 <= (-strainy):
                        if strain1 > (-strainy):
                            keep_doing = True
            x0 = x1

            # 3.  calculate Mn
            A2 = 0
            P_cal = 0
            Cc = 0.85 * fc * beta1 * x1 * bc
            A2 += Cc * (d1 - beta1 * x1 / 2)

            P_cal += Cc
            for i in range(num):
                # assume the bottom row of rebar is yielded
                if i == 0:
                    As = num * single_r_area
                    T1 = As * fy
                    P_cal += -1 * T1
                    continue
                else:
                    if i == (num - 1):
                        As = num * single_r_area
                    else:
                        As = 2 * single_r_area
                    d = (
                        bc
                        - cover
                        - 1.2701159
                        - single_r_d / 2
                        - (bc - 2 * cover - 1.2701159 * 2 - single_r_d)
                        / (num - 1)
                        * (i)
                    )
                    strain = 0.003 * (d - x1) / x1
                    # T and do yield
                    if strain >= strainy:
                        T = As * fy
                        A2 += -1 * T * abs(d1 - d)
                        P_cal += -1 * T
                    # T and do not yield
                    elif strain < strainy and strain >= 0:
                        T = As * 2.04 * (10**6) * strain
                        A2 += -1 * T * (d1 - d)
                        P_cal += -1 * T
                    # Cs and do not yield
                    elif strain < 0 and strain > (-strainy):
                        Cs = As * (2.04 * (10**6) * abs(strain) - 0.85 * fc)
                        A2 += Cs * (d1 - d)
                        P_cal += 1 * Cs
                    # Cs and do yield
                    elif strain <= (-strainy):
                        Cs = As * (fy - 0.85 * fc)
                        A2 += Cs * (d1 - d)
                        P_cal += 1 * Cs

            d2 = bc / 2 - cover - 1.2701159 - single_r_d / 2
            e = A2 / P_cal - d2
            Mn = P_cal * e

    return Mn


def sq_col_My(bc: int, fc: int, fy: int, r_ratio: float, Pn: float):
    """
    column must be square section
    bc (cm) : width and depth of the column
    fc (kgf/cm2) : fc'
    fy (kgf/cm2) : fy
    r_ratio (%) : reinforcement ratio in percent
    Pn (kgf) : axial load of column
    """

    beta1 = get_beta1(fc)
    num, single_r_area = decide_column_rebar_num_and_area(bc, r_ratio)
    cover = 4
    single_r_d = (single_r_area / np.pi) ** (1 / 2) * 2
    d1 = (
        bc - cover - single_r_d / 2 - 1.2701159
    )  # 1.2701159cm is the diameter of #4 rebar which is used for confinement
    # d1 = 0.8*bc
    strainy = fy / (2.04 * (10**6))
    Ec = 12000 * (fc ** (1 / 2))
    Es = 2.04 * (10**6)

    # guess an x first
    xb = 0

    # calculate Mn with Pn = Cc+Cs-T
    x0 = xb
    keep_doing = True
    while keep_doing == True:
        sigma_As_T_yielded = 0
        sigma_As_d_T_not_yielded = 0
        sigma_As_T_not_yielded = 0
        sigma_As_Cs_yielded = 0
        sigma_As_d_Cs_not_yielded = 0
        sigma_As_Cs_not_yielded = 0
        sigma_As_d_Cs_yielded = 0
        A = 0
        #  1.  calculate x1 first
        # first row of tension rebar is just yielded  strain = 0.002
        for i in range(num):
            # the bottom row of rebar
            if i == 0:
                As = num * single_r_area
                sigma_As_T_yielded += As
            else:
                if i == (num - 1):
                    As = num * single_r_area
                else:
                    As = 2 * single_r_area
                d = (
                    bc
                    - cover
                    - 1.2701159
                    - single_r_d / 2
                    - (bc - 2 * cover - 1.2701159 * 2 - single_r_d) / (num - 1) * (i)
                )
                # use former x0 to decide whether T or Cs and yielded or not
                strain = strainy * (d - x0) / (d1 - x0)

                # T must not yield
                if strain >= 0:
                    sigma_As_d_T_not_yielded += As * d
                    sigma_As_T_not_yielded += As
                # Cs and do not yield
                elif strain < 0 and strain > (-strainy):
                    sigma_As_d_Cs_not_yielded += As * d
                    sigma_As_Cs_not_yielded += As
                # Cs and do yield
                elif strain <= (-strainy):
                    sigma_As_Cs_yielded += As
                    sigma_As_d_Cs_yielded += As * d

        x1 = get_column_x_My(
            fy,
            fc,
            beta1,
            bc,
            Pn,
            sigma_As_T_yielded,
            sigma_As_d_T_not_yielded,
            sigma_As_T_not_yielded,
            sigma_As_Cs_yielded,
            sigma_As_d_Cs_not_yielded,
            sigma_As_Cs_not_yielded,
            sigma_As_d_Cs_yielded,
            d1,
        )
        # 2. test if yielding and T Cs condition is still the same between x0 and x1
        #    if not every row the same then keep doing, else stop doing

        keep_doing = False
        for i in range(num):
            # the bottom row of rebar
            if i == 0:
                continue
            else:
                d = (
                    bc
                    - cover
                    - 1.2701159
                    - single_r_d / 2
                    - (bc - 2 * cover - 1.2701159 * 2 - single_r_d) / (num - 1) * (i)
                )
                # use former x0 to decide whether T or Cs and yielded or not
                strain0 = strainy * (d - x0) / (d1 - x0)
                strain1 = strainy * (d - x1) / (d1 - x1)
                # T and do yield
                if strain0 >= strainy:
                    if strain1 < strainy:
                        keep_doing = True
                # T and do not yield
                elif strain0 >= 0 and strain0 < strainy:
                    if strain1 < 0 or strain1 >= strainy:
                        keep_doing = True
                # Cs and do not yield
                elif strain0 < 0 and strain0 > (-strainy):
                    if strain1 >= 0 or strain1 <= (-strainy):
                        keep_doing = True
                # Cs and do yield
                elif strain0 <= (-strainy):
                    if strain1 > (-strainy):
                        keep_doing = True
        x0 = x1

        # 3.  calculate My
        A2 = 0
        P_cal = 0
        Cc = Ec / 2 * bc * (x1**2) * strainy / (d1 - x1)
        A2 += Cc * (d1 - x1 / 3)
        P_cal += Cc
        for i in range(num):
            # assume the bottom row of rebar is yielded
            if i == 0:
                As = num * single_r_area
                T1 = As * fy
                P_cal += -1 * T1

                continue
            else:
                if i == (num - 1):
                    As = num * single_r_area
                else:
                    As = 2 * single_r_area
                d = (
                    bc
                    - cover
                    - 1.2701159
                    - single_r_d / 2
                    - (bc - 2 * cover - 1.2701159 * 2 - single_r_d) / (num - 1) * (i)
                )
                strain = strainy * (d - x1) / (d1 - x1)
                # T and do yield
                if strain >= strainy:
                    T = As * fy
                    A2 += -1 * T * (d1 - d)
                    P_cal += -1 * T
                # T and do not yield
                elif strain < strainy and strain >= 0:
                    T = As * Es * strain
                    A2 += -1 * T * (d1 - d)
                    P_cal += -1 * T
                # Cs and do not yield
                elif strain < 0 and strain > (-strainy):
                    Cs = As * abs(strain) * (Es - Ec)
                    A2 += Cs * (d1 - d)
                    P_cal += 1 * Cs
                # Cs and do yield
                elif strain <= (-strainy):
                    Cs = As * (fy - Ec * strain)
                    A2 += Cs * (d1 - d)
                    P_cal += 1 * Cs
        d2 = d1 - bc / 2
        e = A2 / P_cal - d2
        My = P_cal * e

    return My


def sq_col_curve_parameters(
    Mn: float,
    My: float,
    Hc: float,
    bc: float,
    fyt: int,
    fc: int,
    r_ratio: float,
    P: float,
):
    """
    column must be square section
    Mn : nominal moment strength
    My : yielding moment strength
    Hc(cm) : clear length of the column
    bc (cm) : width and depth of the column
    fyt (kgf/cm2) : fy of the shear reinforcement
    fc (kgf/cm2) : fc'
    r_ratio (%) : reinforcement ratio in percent
    P (kgf) : axial load

    """
    # set up all the parameters
    num, single_r_area = decide_column_rebar_num_and_area(bc, r_ratio)
    cover = 4
    single_r_d = 2 * ((single_r_area / np.pi) ** (1 / 2))
    dc = (
        bc - 2 * cover - 1.2701159
    )  # 1.2701159cm is the diameter of #4 rebar which is used for confinement
    d1 = (
        bc - cover - single_r_d / 2 - 1.2701159
    )  # 1.2701159cm is the diameter of #4 rebar which is used for confinement
    Ec = 12000 * (fc ** (1 / 2))
    Ast = num * ((1.27 / 2) ** 2) * np.pi
    spacing = 10
    Ag = bc * bc
    yielded_or_not1 = "no"
    yielded_or_not2 = "yes"
    h = bc
    Ieff1 = get_Ieff(yielded_or_not1, P, fc, bc, h)
    Ieff2 = get_Ieff(yielded_or_not2, P, fc, bc, h)

    # start calculation
    Vmn = 2 * Mn / Hc
    Vy = 2 * My / Hc
    deltafmn = Vmn * (Hc**3) / (12 * Ec * Ieff2)
    deltafy = Vy * (Hc**3) / (12 * Ec * Ieff1)
    shear_r_ratio = Ast / bc / spacing
    vm = Vmn / bc / d1
    deltas = (
        3 / 100
        + 4 * shear_r_ratio
        - 1 / 133 * vm / (fc ** (1 / 2))
        - 1 / 40 * P / Ag / fc
    ) * Hc
    if deltas < (1 / 100 * Hc):
        deltas = 1 / 100 * Hc
    deltaa = (
        4
        / 100
        * (1 + (math.tan(math.radians(65))) ** (2))
        / (
            (math.tan(math.radians(65)))
            + P * spacing / (Ast * fyt * dc * (math.tan(math.radians(65))))
        )
    ) * Hc

    c = (deltafmn - Vmn / Vy * deltafy) / Hc
    d = (deltas - Vmn / Vy * deltafy) / Hc
    e = deltaa / Hc

    return c, d, e


def get_column_x_Mn(
    fy,
    fc,
    beta1,
    bc,
    Pn,
    sigma_As_T_yielded,
    sigma_As_d_T_not_yielded,
    sigma_As_T_not_yielded,
    sigma_As_Cs_yielded,
    sigma_As_d_Cs_not_yielded,
    sigma_As_Cs_not_yielded,
):
    a = 0.85 * fc * beta1 * bc
    b = (
        -1 * sigma_As_T_yielded * fy
        + 6120 * sigma_As_T_not_yielded
        + sigma_As_Cs_yielded * (fy - 0.85 * fc)
        + 6120 * sigma_As_Cs_not_yielded
        - 0.85 * fc * sigma_As_Cs_not_yielded
        - Pn
    )
    c = -1 * 6120 * sigma_As_d_T_not_yielded - 6120 * sigma_As_d_Cs_not_yielded
    x = (-1 * b + (b * b - 4 * a * c) ** (1 / 2)) / (2 * a)
    if x <= 0:
        raise Exception(f"x calculation error! x = {x}")
    elif x > bc:
        x_minus = (-1 * b - (b * b - 4 * a * c) ** (1 / 2)) / (2 * a)
        if x_minus < 0:
            raise Exception(f"x calculation error! x = {x} and second x = {x_minus}")
        else:
            x = x_minus
    return x


def get_column_x_My(
    fy,
    fc,
    beta1,
    bc,
    Pn,
    sigma_As_T_yielded,
    sigma_As_d_T_not_yielded,
    sigma_As_T_not_yielded,
    sigma_As_Cs_yielded,
    sigma_As_d_Cs_not_yielded,
    sigma_As_Cs_not_yielded,
    sigma_As_d_Cs_yielded,
    d1,
):
    Es = 2.04 * (10**6)
    strainy = fy / Es
    Ec = 12000 * (fc ** (1 / 2))
    a = 1 / 2 * Ec * bc * strainy
    b = (
        sigma_As_T_yielded * fy
        + Es * strainy * sigma_As_T_not_yielded
        - sigma_As_Cs_yielded * (fy + Ec * strainy)
        + strainy * (Es - Ec) * sigma_As_Cs_not_yielded
        + Pn
    )
    c = (
        -1 * Es * strainy * sigma_As_d_T_not_yielded
        - strainy * (Es - Ec) * sigma_As_d_Cs_not_yielded
        - sigma_As_T_yielded * fy * d1
        + sigma_As_Cs_yielded * fy * d1
        + sigma_As_d_Cs_yielded * Ec * strainy
        - Pn * d1
    )
    x = (-1 * b + (b * b - 4 * a * c) ** (1 / 2)) / (2 * a)
    if x <= 0:
        raise Exception(f"x calculation error! x = {x}")
    elif x > bc:
        x_minus = (-1 * b - (b * b - 4 * a * c) ** (1 / 2)) / (2 * a)
        if x_minus < 0:
            raise Exception(f"x calculation error! x = {x} and second x  = {x_minus}")
        else:
            x = x_minus
    return x


def get_Ieff(yielded_or_not: str, P: float, fc: int, bc: float, h: float):
    """

    yielded_or_not : 'yes' or 'no'
    P (kgf) : axial load
    fc (kgf/cm2) : fc'
    bc (cm) : section width
    h (cm): section depth


    """
    Ag = bc * h
    Ig = 1 / 12 * bc * (h**3)

    if yielded_or_not == "no":
        if P <= 0.1 * fc * Ag:
            Ieff = 0.3 * Ig
        elif P >= 0.5 * fc * Ag:
            Ieff = 0.7 * Ig
        else:
            factor = (0.7 - 0.3) / (0.5 * fc * Ag - 0.1 * fc * Ag) * (
                P - 0.1 * fc * Ag
            ) + 0.3
            Ieff = factor * Ig

    elif yielded_or_not == "yes":
        if P <= 0.1 * fc * Ag:
            Ieff = 0.15 * Ig
        elif P >= 0.5 * fc * Ag:
            Ieff = 0.35 * Ig
        else:
            factor = (0.35 - 0.15) / (0.5 * fc * Ag - 0.1 * fc * Ag) * (
                P - 0.1 * fc * Ag
            ) + 0.15
            Ieff = factor * Ig

    else:
        raise Exception(
            'please type "yes" or "no" for the first variable of get_Ieff !'
        )

    return Ieff


def decide_column_rebar_num_and_area(column_b: int, r_ratio: float):
    if column_b == 80:
        num = 6
    elif column_b == 85 or column_b == 90:
        num = 7
    elif column_b == 95 or column_b == 100 or column_b == 105:
        num = 8
    elif column_b == 110 or column_b == 115:
        num = 9
    elif column_b == 120 or column_b == 125:
        num = 10
    elif column_b == 130 or column_b == 135:
        num = 11
    elif column_b == 140 or column_b == 145 or column_b == 150:
        num = 12
    elif column_b == 155 or column_b == 160:
        num = 13
    else:
        raise Exception(f"no column size{column_b}!")

    total_num = (num - 1) * 4
    area = column_b**2
    total_r_area = area * r_ratio / 100
    single_r_area = total_r_area / total_num

    return num, single_r_area


def get_beta1(fc):

    if fc >= 560:
        beta1 = 0.65
    elif fc < 560 and fc >= 490:
        beta1 = 0.65 + (0.7 - 0.65) * (560 - fc) / (560 - 490)
    elif fc < 490 and fc >= 420:
        beta1 = 0.7 + (0.75 - 0.7) * (490 - fc) / (490 - 420)
    elif fc < 420 and fc >= 350:
        beta1 = 0.75 + (0.8 - 0.75) * (420 - fc) / (420 - 350)
    else:
        beta1 = 0.85

    return beta1
