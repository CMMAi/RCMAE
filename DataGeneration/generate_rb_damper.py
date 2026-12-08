import random
import os
import json
import numpy as np


def decide_rb(
    rb_yes_or_no,
    nrb_or_not,
    qd_list,
    T2_list,
    total_mass,
    x_grid_file,
    y_grid_file,
    tar_dir,
):
    # 0. transfer T2 to K2, Qd actual value
    K2_list = []
    for T2 in T2_list:
        K2 = total_mass * 4 * (np.pi**2) / (T2**2)
        K2_list += [K2]

    Qd_value_list = []
    g = 980.665
    for Qd in qd_list:
        Qd_value = Qd * total_mass * g / 100
        Qd_value_list += [Qd_value]

    # 1. choose the parameters
    if rb_yes_or_no == "yes":
        if nrb_or_not == "yes":
            Qd1 = 0
            Qd2 = random.choice(Qd_value_list)
            K21 = random.choice(K2_list)
            K22 = random.choice(K2_list)
        elif nrb_or_not == "no":
            Qd1 = random.choice(Qd_value_list)
            Qd2 = random.choice(Qd_value_list)
            K21 = random.choice(K2_list)
            K22 = random.choice(K2_list)
        else:
            raise Exception('Please type "yes" or "no" for nrb_or_not')
            return
    elif rb_yes_or_no == "no":
        Qd1 = 0
        Qd2 = 0
        K21 = 0
        K22 = 0
    else:
        raise Exception('Please type "yes" or "no" for rb_yes_or_no')
        return

    # extract x_grid and y_grid
    x_grid_open = open(x_grid_file, "r").read()
    x_grid = x_grid_open.split(" ")
    pop_list = []
    for j in range(len(x_grid)):
        if x_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        x_grid.pop(i)

    y_grid_open = open(y_grid_file, "r").read()
    y_grid = y_grid_open.split(" ")
    pop_list = []
    for j in range(len(y_grid)):
        if y_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        y_grid.pop(i)

    x_grid_num = []
    y_grid_num = []
    for i in range(len(x_grid)):
        x_grid_num += [i]
    for j in range(len(y_grid)):
        y_grid_num += [j]

    rb_picked = [
        [
            Qd1 / len(x_grid_num) / len(y_grid_num),
            K21 / len(x_grid_num) / len(y_grid_num),
        ],
        [
            Qd2 / len(x_grid_num) / len(y_grid_num),
            K22 / len(x_grid_num) / len(y_grid_num),
        ],
    ]
    rb_dict = {}
    # 2. assign rb to nodes
    rounds = min((len(x_grid) + 1) // 2, (len(y_grid) + 1) // 2)
    x_grid_whole = x_grid_num
    y_grid_whole = y_grid_num

    total_k2 = 0
    total_Qd = 0
    count = 0
    no_Qd0 = True
    every_Qd0 = True
    for round in range(rounds):
        picks = max((len(x_grid_whole) + 1) // 2, (len(y_grid_whole) + 1) // 2)
        first = True

        for pick in range(picks):
            rb = random.choice(rb_picked)

            # to make sure there is at least one rubber bearing is NRB
            if pick == picks - 1 and round == rounds - 1 and no_Qd0 == True:
                rb = rb_picked[0]
            # to make sure there is at least one rubber bearing is LRB
            elif pick == picks - 1 and round == rounds - 1 and every_Qd0 == True:
                rb = rb_picked[1]

            Qd = rb[0]
            K2 = rb[1]
            K1 = calculate_k1(K2, Qd)
            alpha1 = K2 / K1
            if Qd == 0:
                no_Qd0 = False
                alpha1 = 1
            else:
                every_Qd0 = False

            # x span
            if ((len(x_grid_whole) + 1) // 2) >= (pick + 1):
                x1 = x_grid_whole[pick]
                x2 = x_grid_whole[(-1 * (pick + 1))]
                y1 = y_grid_whole[0]
                y2 = y_grid_whole[-1]

                if x1 == x2 and y1 != y2:
                    node1_name = f"1{int(x1):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F{0}{0}9
                    node_x = x_grid[x1]
                    node_y = y_grid[y1]
                    base_node1_name = f"1{int(x1):01d}{int(y1):01d}000"
                    rb1_name = (
                        f"7{int(x1):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                    )
                    rb_dict[rb1_name] = [
                        node1_name,
                        node_x,
                        node_y,
                        base_node1_name,
                        Qd,
                        K2,
                        alpha1,
                    ]
                    total_k2 += K2
                    total_Qd += Qd
                    count += 1

                    node2_name = f"1{int(x1):01d}{int(y2):01d}9"  # rubber bearing node_name = 1F00009
                    node_x = x_grid[x1]
                    node_y = y_grid[y2]
                    base_node2_name = f"1{int(x1):01d}{int(y2):01d}000"
                    rb2_name = (
                        f"7{int(x1):01d}{int(y2):01d}"  # rubber bearing name = 7{0}{0}
                    )
                    rb_dict[rb2_name] = [
                        node2_name,
                        node_x,
                        node_y,
                        base_node2_name,
                        Qd,
                        K2,
                        alpha1,
                    ]
                    total_k2 += K2
                    total_Qd += Qd
                    count += 1

                elif x1 == x2 and y1 == y2:
                    node1_name = f"1{int(x1):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F{0}{0}9
                    node_x = x_grid[x1]
                    node_y = y_grid[y1]
                    base_node1_name = f"1{int(x1):01d}{int(y1):01d}000"
                    rb1_name = (
                        f"7{int(x1):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                    )
                    rb_dict[rb1_name] = [
                        node1_name,
                        node_x,
                        node_y,
                        base_node1_name,
                        Qd,
                        K2,
                        alpha1,
                    ]
                    total_k2 += K2
                    total_Qd += Qd
                    count += 1

                elif x1 != x2 and y1 == y2:
                    node1_name = f"1{int(x1):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F{0}{0}9
                    node_x = x_grid[x1]
                    node_y = y_grid[y1]
                    base_node1_name = f"1{int(x1):01d}{int(y1):01d}000"
                    rb1_name = (
                        f"7{int(x1):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                    )
                    rb_dict[rb1_name] = [
                        node1_name,
                        node_x,
                        node_y,
                        base_node1_name,
                        Qd,
                        K2,
                        alpha1,
                    ]
                    total_k2 += K2
                    total_Qd += Qd
                    count += 1

                    node2_name = f"1{int(x2):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F00009
                    node_x = x_grid[x2]
                    node_y = y_grid[y1]
                    base_node2_name = f"1{int(x2):01d}{int(y1):01d}000"
                    rb2_name = (
                        f"7{int(x2):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                    )
                    rb_dict[rb2_name] = [
                        node2_name,
                        node_x,
                        node_y,
                        base_node2_name,
                        Qd,
                        K2,
                        alpha1,
                    ]
                    total_k2 += K2
                    total_Qd += Qd
                    count += 1

                elif x1 != x2 and y1 != y2:
                    node1_name = f"1{int(x1):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F{0}{0}9
                    node_x = x_grid[x1]
                    node_y = y_grid[y1]
                    base_node1_name = f"1{int(x1):01d}{int(y1):01d}000"
                    rb1_name = (
                        f"7{int(x1):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                    )
                    rb_dict[rb1_name] = [
                        node1_name,
                        node_x,
                        node_y,
                        base_node1_name,
                        Qd,
                        K2,
                        alpha1,
                    ]
                    total_k2 += K2
                    total_Qd += Qd
                    count += 1

                    node2_name = f"1{int(x2):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F00009
                    node_x = x_grid[x2]
                    node_y = y_grid[y1]
                    base_node2_name = f"1{int(x2):01d}{int(y1):01d}000"
                    rb2_name = (
                        f"7{int(x2):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                    )
                    rb_dict[rb2_name] = [
                        node2_name,
                        node_x,
                        node_y,
                        base_node2_name,
                        Qd,
                        K2,
                        alpha1,
                    ]
                    total_k2 += K2
                    total_Qd += Qd
                    count += 1

                    node3_name = f"1{int(x1):01d}{int(y2):01d}9"  # rubber bearing node_name = 1F{0}{0}9
                    node_x = x_grid[x1]
                    node_y = y_grid[y2]
                    base_node3_name = f"1{int(x1):01d}{int(y2):01d}000"
                    rb3_name = (
                        f"7{int(x1):01d}{int(y2):01d}"  # rubber bearing name = 7{0}{0}
                    )
                    rb_dict[rb3_name] = [
                        node3_name,
                        node_x,
                        node_y,
                        base_node3_name,
                        Qd,
                        K2,
                        alpha1,
                    ]
                    total_k2 += K2
                    total_Qd += Qd
                    count += 1

                    node4_name = f"1{int(x2):01d}{int(y2):01d}9"  # rubber bearing node_name = 1F00009
                    node_x = x_grid[x2]
                    node_y = y_grid[y2]
                    base_node4_name = f"1{int(x2):01d}{int(y2):01d}000"
                    rb4_name = (
                        f"7{int(x2):01d}{int(y2):01d}"  # rubber bearing name = 7{0}{0}
                    )
                    rb_dict[rb4_name] = [
                        node4_name,
                        node_x,
                        node_y,
                        base_node4_name,
                        Qd,
                        K2,
                        alpha1,
                    ]
                    total_k2 += K2
                    total_Qd += Qd
                    count += 1

            # y span
            if first == False:
                if ((len(y_grid_whole) + 1) // 2) >= (pick + 1):
                    x1 = x_grid_whole[0]
                    x2 = x_grid_whole[-1]
                    y1 = y_grid_whole[pick]
                    y2 = y_grid_whole[(-1 * (pick + 1))]

                    if x1 == x2 and y1 != y2:
                        node1_name = f"1{int(x1):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F{0}{0}9
                        node_x = x_grid[x1]
                        node_y = y_grid[y1]
                        base_node1_name = f"1{int(x1):01d}{int(y1):01d}000"
                        rb1_name = f"7{int(x1):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                        rb_dict[rb1_name] = [
                            node1_name,
                            node_x,
                            node_y,
                            base_node1_name,
                            Qd,
                            K2,
                            alpha1,
                        ]
                        total_k2 += K2
                        total_Qd += Qd
                        count += 1

                        node2_name = f"1{int(x1):01d}{int(y2):01d}9"  # rubber bearing node_name = 1F00009
                        node_x = x_grid[x1]
                        node_y = y_grid[y2]
                        base_node2_name = f"1{int(x1):01d}{int(y2):01d}000"
                        rb2_name = f"7{int(x1):01d}{int(y2):01d}"  # rubber bearing name = 7{0}{0}
                        rb_dict[rb2_name] = [
                            node2_name,
                            node_x,
                            node_y,
                            base_node2_name,
                            Qd,
                            K2,
                            alpha1,
                        ]
                        total_k2 += K2
                        total_Qd += Qd
                        count += 1

                    elif x1 == x2 and y1 == y2:
                        node1_name = f"1{int(x1):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F{0}{0}9
                        node_x = x_grid[x1]
                        node_y = y_grid[y1]
                        base_node1_name = f"1{int(x1):01d}{int(y1):01d}000"
                        rb1_name = f"7{int(x1):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                        rb_dict[rb1_name] = [
                            node1_name,
                            node_x,
                            node_y,
                            base_node1_name,
                            Qd,
                            K2,
                            alpha1,
                        ]
                        total_k2 += K2
                        total_Qd += Qd
                        count += 1

                    elif x1 != x2 and y1 == y2:
                        node1_name = f"1{int(x1):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F{0}{0}9
                        node_x = x_grid[x1]
                        node_y = y_grid[y1]
                        base_node1_name = f"1{int(x1):01d}{int(y1):01d}000"
                        rb1_name = f"7{int(x1):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                        rb_dict[rb1_name] = [
                            node1_name,
                            node_x,
                            node_y,
                            base_node1_name,
                            Qd,
                            K2,
                            alpha1,
                        ]
                        total_k2 += K2
                        total_Qd += Qd
                        count += 1

                        node2_name = f"1{int(x2):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F00009
                        node_x = x_grid[x2]
                        node_y = y_grid[y1]
                        base_node2_name = f"1{int(x2):01d}{int(y1):01d}000"
                        rb2_name = f"7{int(x2):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                        rb_dict[rb2_name] = [
                            node2_name,
                            node_x,
                            node_y,
                            base_node2_name,
                            Qd,
                            K2,
                            alpha1,
                        ]
                        total_k2 += K2
                        total_Qd += Qd
                        count += 1

                    elif x1 != x2 and y1 != y2:
                        node1_name = f"1{int(x1):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F{0}{0}9
                        node_x = x_grid[x1]
                        node_y = y_grid[y1]
                        base_node1_name = f"1{int(x1):01d}{int(y1):01d}000"
                        rb1_name = f"7{int(x1):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                        rb_dict[rb1_name] = [
                            node1_name,
                            node_x,
                            node_y,
                            base_node1_name,
                            Qd,
                            K2,
                            alpha1,
                        ]
                        total_k2 += K2
                        total_Qd += Qd
                        count += 1

                        node2_name = f"1{int(x2):01d}{int(y1):01d}9"  # rubber bearing node_name = 1F00009
                        node_x = x_grid[x2]
                        node_y = y_grid[y1]
                        base_node2_name = f"1{int(x2):01d}{int(y1):01d}000"
                        rb2_name = f"7{int(x2):01d}{int(y1):01d}"  # rubber bearing name = 7{0}{0}
                        rb_dict[rb2_name] = [
                            node2_name,
                            node_x,
                            node_y,
                            base_node2_name,
                            Qd,
                            K2,
                            alpha1,
                        ]
                        total_k2 += K2
                        total_Qd += Qd
                        count += 1

                        node3_name = f"1{int(x1):01d}{int(y2):01d}9"  # rubber bearing node_name = 1F{0}{0}9
                        node_x = x_grid[x1]
                        node_y = y_grid[y2]
                        base_node3_name = f"1{int(x1):01d}{int(y2):01d}000"
                        rb3_name = f"7{int(x1):01d}{int(y2):01d}"  # rubber bearing name = 7{0}{0}
                        rb_dict[rb3_name] = [
                            node3_name,
                            node_x,
                            node_y,
                            base_node3_name,
                            Qd,
                            K2,
                            alpha1,
                        ]
                        total_k2 += K2
                        total_Qd += Qd
                        count += 1

                        node4_name = f"1{int(x2):01d}{int(y2):01d}9"  # rubber bearing node_name = 1F00009
                        node_x = x_grid[x2]
                        node_y = y_grid[y2]
                        base_node4_name = f"1{int(x2):01d}{int(y2):01d}000"
                        rb4_name = f"7{int(x2):01d}{int(y2):01d}"  # rubber bearing name = 7{0}{0}
                        rb_dict[rb4_name] = [
                            node4_name,
                            node_x,
                            node_y,
                            base_node4_name,
                            Qd,
                            K2,
                            alpha1,
                        ]
                        total_k2 += K2
                        total_Qd += Qd
                        count += 1
            first = False
        # print(count)
        if len(x_grid_whole) == 1:
            x_grid_whole.pop(0)
        else:
            x_grid_whole.pop(0)
            x_grid_whole.pop(-1)

        if len(y_grid_whole) == 1:
            y_grid_whole.pop(0)
        else:
            y_grid_whole.pop(0)
            y_grid_whole.pop(-1)

    # print(f'count = {count}')
    Structure_folder = tar_dir + "/Structure"
    if os.path.exists(Structure_folder) == False:
        os.mkdir(Structure_folder)

    rb_dict_file_path = Structure_folder + "/rb.txt"
    with open(rb_dict_file_path, "w") as f:
        f.write(json.dumps(rb_dict))

    total_dict = {}
    total_dict["mass"] = total_mass
    total_dict["K2"] = total_k2
    total_dict["Qd"] = total_Qd

    total_dict_file_path = Structure_folder + "/rb_total.txt"
    with open(total_dict_file_path, "w") as f:
        f.write(json.dumps(total_dict))

    return total_k2, total_Qd


def decide_vd(
    rb_yes_or_no,
    d_r_list,
    alpha_list,
    total_k2,
    total_Qd,
    total_mass,
    x_grid_file,
    y_grid_file,
    tar_dir,
):
    # 1. choose the parameters
    if rb_yes_or_no == "yes":
        dr = random.choice(d_r_list)
        alpha = random.choice(alpha_list)

    elif rb_yes_or_no == "no":
        dr = 0
        alpha = 0
        return
    else:
        raise Exception('Please type "yes" or "no" for rb_yes_or_no')
        return
    # 1.1 get Cd
    Teff, Dd = iterate_Teff_Dd(total_k2, total_Qd, total_mass, dr)
    Keff = 4 * np.pi**2 * total_mass / Teff**2
    vd_lambda = get_lambda(alpha)
    Cd = (
        dr
        * ((2 * np.pi) ** (3 - alpha))
        * (Teff ** (alpha - 2))
        * total_mass
        / vd_lambda
        / (Dd ** (alpha - 1))
    )

    # extract x_grid and y_grid
    x_grid_open = open(x_grid_file, "r").read()
    x_grid = x_grid_open.split(" ")
    pop_list = []
    for j in range(len(x_grid)):
        if x_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        x_grid.pop(i)

    y_grid_open = open(y_grid_file, "r").read()
    y_grid = y_grid_open.split(" ")
    pop_list = []
    for j in range(len(y_grid)):
        if y_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        y_grid.pop(i)

    x_grid_num = []
    y_grid_num = []
    for i in range(len(x_grid)):
        x_grid_num += [i]
    for j in range(len(y_grid)):
        y_grid_num += [j]

    total_x_span = len(x_grid_num)
    total_y_span = len(y_grid_num)

    vd_dict = {}
    # extra 4 nodes at the base of column for viscous damper
    if (total_x_span % 2) == 0:
        x1 = int(total_x_span / 2 - 1)
        node_x = x_grid[x1]
        y1 = 0
        node_y = y_grid[y1]
        node1_name = (
            f"1{int(x1):01d}{int(y1):01d}8"  # viscous damper node_name = 1F{0}{0}8
        )
        base_node1_name = f"1{int(x1):01d}{int(y1):01d}000"
        vd1_name = f"6{int(x1):01d}{int(y1):01d}"  # viscous damper name = 6{0}{0}
        vd_dict[vd1_name] = [
            node1_name,
            int(node_x) + 150,
            node_y,
            base_node1_name,
            Cd / 2,
            alpha,
        ]

        x2 = int(total_x_span / 2)
        node_x = x_grid[x2]
        y2 = int(total_y_span - 1)
        node_y = y_grid[y2]
        node2_name = (
            f"1{int(x2):01d}{int(y2):01d}8"  # viscous damper node_name = 1F{0}{0}8
        )
        base_node2_name = f"1{int(x2):01d}{int(y2):01d}000"
        vd2_name = f"6{int(x2):01d}{int(y2):01d}"  # viscous damper name = 6{0}{0}
        vd_dict[vd2_name] = [
            node2_name,
            int(node_x) + 150,
            node_y,
            base_node2_name,
            Cd / 2,
            alpha,
        ]

    else:
        x1 = int((total_x_span - 1) / 2)
        node_x = x_grid[x1]
        y1 = 0
        node_y = y_grid[y1]
        node1_name = (
            f"1{int(x1):01d}{int(y1):01d}8"  # viscous damper node_name = 1F{0}{0}8
        )
        base_node1_name = f"1{int(x1):01d}{int(y1):01d}000"
        vd1_name = f"6{int(x1):01d}{int(y1):01d}"  # viscous damper name = 6{0}{0}
        vd_dict[vd1_name] = [
            node1_name,
            int(node_x) + 150,
            node_y,
            base_node1_name,
            Cd / 2,
            alpha,
        ]

        x2 = int((total_x_span - 1) / 2)
        node_x = x_grid[x2]
        y2 = int(total_y_span - 1)
        node_y = y_grid[y2]
        node2_name = (
            f"1{int(x2):01d}{int(y2):01d}8"  # viscous damper node_name = 1F{0}{0}8
        )
        base_node2_name = f"1{int(x2):01d}{int(y2):01d}000"
        vd2_name = f"6{int(x2):01d}{int(y2):01d}"  # viscous damper name = 6{0}{0}
        vd_dict[vd2_name] = [
            node2_name,
            int(node_x) + 150,
            node_y,
            base_node2_name,
            Cd / 2,
            alpha,
        ]

    if (total_y_span % 2) == 0:
        x3 = 0
        node_x = x_grid[x3]
        y3 = int(total_y_span / 2 - 1)
        node_y = y_grid[y3]
        node3_name = (
            f"1{int(x3):01d}{int(y3):01d}8"  # viscous damper node_name = 1F{0}{0}8
        )
        base_node3_name = f"1{int(x3):01d}{int(y3):01d}000"
        vd3_name = f"6{int(x3):01d}{int(y3):01d}"  # viscous damper name = 6{0}{0}
        vd_dict[vd3_name] = [
            node3_name,
            node_x,
            int(node_y) + 150,
            base_node3_name,
            Cd / 2,
            alpha,
        ]

        x4 = total_x_span - 1
        node_x = x_grid[x4]
        y4 = int(total_y_span / 2)
        node_y = y_grid[y4]
        node4_name = (
            f"1{int(x4):01d}{int(y4):01d}8"  # viscous damper node_name = 1F{0}{0}8
        )
        base_node4_name = f"1{int(x4):01d}{int(y4):01d}000"
        vd4_name = f"6{int(x4):01d}{int(y4):01d}"  # viscous damper name = 7{0}{0}
        vd_dict[vd4_name] = [
            node4_name,
            node_x,
            int(node_y) + 150,
            base_node4_name,
            Cd / 2,
            alpha,
        ]

    else:
        x3 = 0
        node_x = x_grid[x3]
        y3 = int((total_y_span - 1) / 2)
        node_y = y_grid[y3]
        node3_name = (
            f"1{int(x3):01d}{int(y3):01d}8"  # viscous damper node_name = 1F{0}{0}8
        )
        base_node3_name = f"1{int(x3):01d}{int(y3):01d}000"
        vd3_name = f"6{int(x3):01d}{int(y3):01d}"  # viscous damper name = 6{0}{0}
        vd_dict[vd3_name] = [
            node3_name,
            node_x,
            int(node_y) + 150,
            base_node3_name,
            Cd / 2,
            alpha,
        ]

        x4 = int(total_x_span - 1)
        node_x = x_grid[x4]
        y4 = int((total_y_span - 1) / 2)
        node_y = y_grid[y4]
        node4_name = (
            f"1{int(x4):01d}{int(y4):01d}8"  # viscous damper node_name = 1F{0}{0}8
        )
        base_node4_name = f"1{int(x4):01d}{int(y4):01d}000"
        vd4_name = f"6{int(x4):01d}{int(y4):01d}"  # viscous damper name = 7{0}{0}
        vd_dict[vd4_name] = [
            node4_name,
            node_x,
            int(node_y) + 150,
            base_node4_name,
            Cd / 2,
            alpha,
        ]

    Structure_folder = tar_dir + "/Structure"
    if os.path.exists(Structure_folder) == False:
        os.mkdir(Structure_folder)

    vd_dict_file_path = Structure_folder + "/vd.txt"
    with open(vd_dict_file_path, "w") as f:
        f.write(json.dumps(vd_dict))

    total_dict = {}
    total_dict["mass"] = total_mass
    total_dict["Damping_Ratio"] = dr
    total_dict["alpha"] = alpha
    total_dict["Cd"] = Cd

    total_dict_file_path = Structure_folder + "/vd_total.txt"
    with open(total_dict_file_path, "w") as f:
        f.write(json.dumps(total_dict))


def iterate_Teff_Dd(k2, Qd, total_mass, damping_ratio):
    keep_iterate = True
    Sds = 0.6  # Taipei zone 3
    T0d = 1.05  # Taipei zone 3
    g = 980.665
    # first guess keff = (k1+k2)/2
    k1 = calculate_k1(k2, Qd)
    keff = (k1 + k2) / 2
    Teff = 2 * np.pi * (total_mass / keff) ** (1 / 2)
    Sad = get_Sad(Teff, Sds, T0d)
    Dd_1 = Qd / (keff - k2)

    while keep_iterate == True:
        keff = (Qd + k2 * Dd_1) / Dd_1
        Teff = 2 * np.pi * (total_mass / keff) ** (1 / 2)
        damping_ratio_eff = (
            4 * Qd * (Dd_1 - 1) / 2 / np.pi / keff / (Dd_1**2) + damping_ratio
        )
        Sad = get_Sad(Teff, Sds, T0d)
        b = get_b(Teff, T0d, damping_ratio_eff)
        Dd_2 = g * Sad * (Teff**2) / 4 / (np.pi**2) / b

        Dd_error = abs(Dd_2 - Dd_1) / Dd_2
        if Dd_error >= 10 ** (-6):
            Dd_1 = Dd_2
        else:
            keep_iterate = False

    return Teff, Dd_2


def calculate_k1(k2, Qd):
    k1_1 = 10 * k2
    Fy = k2 * 1 + Qd  # Fy = k2*Dy+Qd, Dy=1cm
    k1_2 = Fy / 1  # k1 = Fy/Dy, Dy = 1cm
    k1 = max(k1_1, k1_2)
    return k1


def get_Sad(T, Sds, T0d):
    if T <= T0d * 0.2:
        Sad = Sds * (0.4 + 3 * T / T0d)
    elif T > T0d * 0.2 and T <= T0d:
        Sad = Sds
    elif T > T0d:
        Sad = Sds * T0d / T

    return Sad


def get_b(T, T0d, damping_ratio):
    if T <= T0d:
        if damping_ratio <= 0.02:
            b = 0.80
        elif damping_ratio <= 0.05 and damping_ratio > 0.02:
            b = (1.0 - 0.8) / (0.05 - 0.02) * (damping_ratio - 0.02) + 0.8
        elif damping_ratio <= 0.1 and damping_ratio > 0.05:
            b = (1.33 - 1.0) / (0.1 - 0.05) * (damping_ratio - 0.05) + 1.0
        elif damping_ratio <= 0.2 and damping_ratio > 0.1:
            b = (1.60 - 1.33) / (0.2 - 0.1) * (damping_ratio - 0.1) + 1.33
        elif damping_ratio <= 0.3 and damping_ratio > 0.2:
            b = (1.79 - 1.60) / (0.3 - 0.2) * (damping_ratio - 0.2) + 1.60
        elif damping_ratio <= 0.4 and damping_ratio > 0.3:
            b = (1.87 - 1.79) / (0.4 - 0.3) * (damping_ratio - 0.3) + 1.79
        elif damping_ratio <= 0.5 and damping_ratio > 0.4:
            b = (1.93 - 1.87) / (0.5 - 0.4) * (damping_ratio - 0.4) + 1.87
        else:
            b = 1.93
    else:
        if damping_ratio <= 0.02:
            b = 0.80
        elif damping_ratio <= 0.05 and damping_ratio > 0.02:
            b = (1.0 - 0.8) / (0.05 - 0.02) * (damping_ratio - 0.02) + 0.8
        elif damping_ratio <= 0.1 and damping_ratio > 0.05:
            b = (1.25 - 1.0) / (0.1 - 0.05) * (damping_ratio - 0.05) + 1.0
        elif damping_ratio <= 0.2 and damping_ratio > 0.1:
            b = (1.50 - 1.25) / (0.2 - 0.1) * (damping_ratio - 0.1) + 1.25
        elif damping_ratio <= 0.3 and damping_ratio > 0.2:
            b = (1.63 - 1.50) / (0.3 - 0.2) * (damping_ratio - 0.2) + 1.50
        elif damping_ratio <= 0.4 and damping_ratio > 0.3:
            b = (1.70 - 1.63) / (0.4 - 0.3) * (damping_ratio - 0.3) + 1.63
        elif damping_ratio <= 0.5 and damping_ratio > 0.4:
            b = (1.75 - 1.70) / (0.5 - 0.4) * (damping_ratio - 0.4) + 1.70
        else:
            b = 1.75
    return b


def get_lambda(vd_alpha):
    """
    use FEMA table
    """
    if vd_alpha <= 0.1:
        vd_lambda = 3.9
    elif vd_alpha <= 0.15 and vd_alpha > 0.1:
        vd_lambda = (3.8 - 3.9) / (0.15 - 0.1) * (vd_alpha - 0.1) + 3.9
    elif vd_alpha <= 0.2 and vd_alpha > 0.15:
        vd_lambda = 3.8
    elif vd_alpha <= 0.25 and vd_alpha > 0.2:
        vd_lambda = (3.7 - 3.8) / (0.25 - 0.2) * (vd_alpha - 0.2) + 3.8
    elif vd_alpha <= 0.3 and vd_alpha > 0.25:
        vd_lambda = 3.7
    elif vd_alpha <= 0.35 and vd_alpha > 0.3:
        vd_lambda = (3.6 - 3.7) / (0.35 - 0.3) * (vd_alpha - 0.3) + 3.7
    elif vd_alpha <= 0.4 and vd_alpha > 0.35:
        vd_lambda = 3.6
    elif vd_alpha <= 0.45 and vd_alpha > 0.4:
        vd_lambda = (3.5 - 3.6) / (0.45 - 0.4) * (vd_alpha - 0.4) + 3.6
    elif vd_alpha <= 0.55 and vd_alpha > 0.45:
        vd_lambda = 3.5
    elif vd_alpha <= 0.6 and vd_alpha > 0.55:
        vd_lambda = (3.4 - 3.5) / (0.6 - 0.55) * (vd_alpha - 0.55) + 3.5
    elif vd_alpha <= 0.65 and vd_alpha > 0.6:
        vd_lambda = 3.4
    elif vd_alpha <= 0.7 and vd_alpha > 0.65:
        vd_lambda = (3.3 - 3.4) / (0.7 - 0.65) * (vd_alpha - 0.65) + 3.4
    elif vd_alpha <= 0.8 and vd_alpha > 0.7:
        vd_lambda = 3.3
    elif vd_alpha <= 0.85 and vd_alpha > 0.8:
        vd_lambda = (3.2 - 3.3) / (0.85 - 0.8) * (vd_alpha - 0.8) + 3.3
    elif vd_alpha <= 0.95 and vd_alpha > 0.85:
        vd_lambda = 3.2
    elif vd_alpha <= 1.0 and vd_alpha > 0.95:
        vd_lambda = (3.1 - 3.2) / (1.0 - 0.95) * (vd_alpha - 0.95) + 3.2
    else:
        raise Exception("alpha too large!")

    return vd_lambda
