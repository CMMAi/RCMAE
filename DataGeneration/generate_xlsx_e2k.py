import numpy as np
import random
import os
import shutil
import random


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


def tributary_area_load(
    x_num,
    y_num,
    x_grid,
    y_grid,
    z_grid,
    load_per_unit_area,
    floor,
    x_beam_size,
    y_beam_size,
    outer_column_size,
    inner_column_size,
):
    """
    becareful of the units
    """
    x_max_num = len(x_grid)
    y_max_num = len(y_grid)

    floor_num = int(floor.replace("F", ""))
    # calculate total floor load per area

    x_beam_num = len(y_grid)
    y_beam_num = len(x_grid)
    inn_col_num = (len(x_grid) - 2) * (len(y_grid) - 2)
    out_col_num = len(x_grid) * len(y_grid) - inn_col_num

    if floor_num == len(z_grid):
        # lower
        lower_floor = f"{floor_num-1}F"
        x_beam_vol = (
            x_beam_size[floor][0]
            * x_beam_size[floor][1]
            * (float(max(x_grid)) - float(min(x_grid)))
        )
        y_beam_vol = (
            y_beam_size[floor][0]
            * y_beam_size[floor][1]
            * (float(max(y_grid)) - float(min(y_grid)))
        )
        inn_col_vol = (
            float(inner_column_size[lower_floor][0])
            * float(inner_column_size[lower_floor][1])
            * (float(z_grid[floor_num - 1]) - float(z_grid[floor_num - 2]))
        )
        out_col_vol = (
            float(outer_column_size[lower_floor][0])
            * float(outer_column_size[lower_floor][1])
            * (float(z_grid[floor_num - 1]) - float(z_grid[floor_num - 2]))
        )

        # concrete density = 2.4gf/cm3
        density = 2.4 * (10 ** (-3))
        total_member_load = density * (
            (x_beam_vol * x_beam_num)
            + (y_beam_vol * y_beam_num)
            + (inn_col_vol / 2 * inn_col_num)
            + (out_col_vol / 2 * out_col_num)
        )
        total_area = (float(max(x_grid)) - float(min(x_grid))) * (
            float(max(y_grid)) - float(min(y_grid))
        )
        total_load_per_area = load_per_unit_area + (total_member_load / total_area)

    elif floor_num == 1:

        inn_col_vol = (
            float(inner_column_size[floor][0])
            * float(inner_column_size[floor][1])
            * (float(z_grid[floor_num]) - float(z_grid[floor_num - 1]))
        )
        out_col_vol = (
            float(outer_column_size[floor][0])
            * float(outer_column_size[floor][1])
            * (float(z_grid[floor_num]) - float(z_grid[floor_num - 1]))
        )

        # concrete density = 2.4gf/cm3
        density = 2.4 * (10 ** (-3))
        total_member_load = density * (
            (inn_col_vol / 2 * inn_col_num) + (out_col_vol / 2 * out_col_num)
        )
        total_area = (float(max(x_grid)) - float(min(x_grid))) * (
            float(max(y_grid)) - float(min(y_grid))
        )
        total_load_per_area = load_per_unit_area + (total_member_load / total_area)
    else:
        # beam
        x_beam_vol = (
            x_beam_size[floor][0]
            * x_beam_size[floor][1]
            * (float(max(x_grid)) - float(min(x_grid)))
        )
        y_beam_vol = (
            y_beam_size[floor][0]
            * y_beam_size[floor][1]
            * (float(max(y_grid)) - float(min(y_grid)))
        )

        # column
        # upper

        upper_inn_col_vol = (
            float(inner_column_size[floor][0])
            * float(inner_column_size[floor][1])
            * (float(z_grid[floor_num]) - float(z_grid[floor_num - 1]))
        )
        upper_out_col_vol = (
            float(outer_column_size[floor][0])
            * float(outer_column_size[floor][1])
            * (float(z_grid[floor_num]) - float(z_grid[floor_num - 1]))
        )
        # lower
        lower_floor = f"{floor_num-1}F"
        lower_inn_col_vol = (
            float(inner_column_size[lower_floor][0])
            * float(inner_column_size[lower_floor][1])
            * (float(z_grid[floor_num - 1]) - float(z_grid[floor_num - 2]))
        )
        lower_out_col_vol = (
            float(outer_column_size[lower_floor][0])
            * float(outer_column_size[lower_floor][1])
            * (float(z_grid[floor_num - 1]) - float(z_grid[floor_num - 2]))
        )

        # concrete density = 2.4gf/cm3
        density = 2.4 * (10 ** (-3))
        total_member_load = density * (
            (x_beam_vol * x_beam_num)
            + (y_beam_vol * y_beam_num)
            + (upper_inn_col_vol / 2 * inn_col_num)
            + (upper_out_col_vol / 2 * out_col_num)
            + (lower_inn_col_vol / 2 * inn_col_num)
            + (lower_out_col_vol / 2 * out_col_num)
        )
        total_area = (float(max(x_grid)) - float(min(x_grid))) * (
            float(max(y_grid)) - float(min(y_grid))
        )

        total_load_per_area = load_per_unit_area + ((total_member_load) / total_area)

    # load for a node
    # x dir
    if x_num == 0:
        x_len_left = 0
        x_len_right = (float(x_grid[x_num + 1]) - float(x_grid[x_num])) / 2
    elif x_num == x_max_num - 1:
        x_len_left = (float(x_grid[x_num]) - float(x_grid[x_num - 1])) / 2
        x_len_right = 0
    else:
        x_len_left = (float(x_grid[x_num]) - float(x_grid[x_num - 1])) / 2
        x_len_right = (float(x_grid[x_num + 1]) - float(x_grid[x_num])) / 2

    # y grid
    if y_num == 0:
        y_len_left = 0
        y_len_right = (float(y_grid[y_num + 1]) - float(y_grid[y_num])) / 2
    elif y_num == y_max_num - 1:
        y_len_left = (float(y_grid[y_num]) - float(y_grid[y_num - 1])) / 2
        y_len_right = 0
    else:
        y_len_left = (float(y_grid[y_num]) - float(y_grid[y_num - 1])) / 2
        y_len_right = (float(y_grid[y_num + 1]) - float(y_grid[y_num])) / 2

    t_area = (x_len_left + x_len_right) * (y_len_left + y_len_right)
    load = t_area * total_load_per_area

    return load


def generate_e2k_files(
    target_dir: str,
    x_grid: list,
    y_grid: list,
    z_grid: list,
    fc_dict: dict,
    x_beam_size,
    y_beam_size,
    outer_column_size,
    inner_column_size,
    x_beam_r_ratio,
    y_beam_r_ratio,
    out_column_r_ratio,
    inn_column_r_ratio,
    x_beam_dict,
    y_beam_dict,
    inner_column_dict,
    outer_column_dict,
    load_per_area,
    base_load_per_area,
):
    """
    return section and element of beams and columns' dictionary for xlsx file
    1. col_dict [col_name]=[[],[]]
    2. beam_dict [beam_name]=[[],[]]
    """
    if os.path.exists(target_dir) == False:
        os.mkdir(target_dir)

    # load or make an e2k file
    e2k_file = os.path.join(target_dir, "etabs_model.e2k")
    f = open(e2k_file, "w")

    # Program
    f.write("$ PROGRAM INFORMATION\n")
    f.write('  PROGRAM  "ETABS"  VERSION "16.0.0"\n')

    # Controls
    f.write("$ CONTROLS\n")
    f.write('  UNITS  "KGF"  "CM"  "C" \n')

    # Stories
    f.write("$ STORIES - IN SEQUENCE FROM TOP\n")
    for num in range(len(z_grid)):
        story = len(z_grid) - num - 1
        if story == 0:
            f.write(f'  STORY "{story+1}F"  ELEV {z_grid[story]} \n')
        else:
            f.write(f'  STORY "{story+1}F"  HEIGHT {z_grid[story]-z_grid[story-1]} \n')

    # Grids
    f.write("$ GRIDS\n")
    f.write('  GRIDSYSTEM "G1"  TYPE "CARTESIAN"  BUBBLESIZE 500\n')
    for x_num in range(len(x_grid)):
        x = x_grid[x_num]
        f.write(
            f'  GRID "G1"  LABEL "X{x_num}"  DIR "X"  COORD {x} VISIBLE "Yes"  BUBBLELOC "End"\n'
        )
    for y_num in range(len(y_grid)):
        y = y_grid[y_num]
        f.write(
            f'  GRID "G1"  LABEL "Y{y_num}"  DIR "Y"  COORD {y} VISIBLE "Yes"  BUBBLELOC "Start"\n'
        )

    # Diaphragm
    f.write("$ DIAPHRAGM NAMES\n")
    f.write('  DIAPHRAGM "D1"    TYPE RIGID\n')

    # Materials
    f.write("$ MATERIAL PROPERTIES\n")
    f.write('  MATERIAL  "C-fc280"    TYPE "Concrete"    WEIGHTPERVOLUME 0 \n')
    f.write(
        '  MATERIAL  "C-fc280"    SYMTYPE "Isotropic"  E 200798.4  U 0.17  A 9.89999989542412E-06 \n'
    )
    f.write('  MATERIAL  "C-fc280"    FC 280 ')
    f.write('  MATERIAL  "C-fc280"  TIMEDEPCONCCODE "CEBFIP90"  \n')
    f.write(
        '  MATERIAL  "C-fc280"  HYSTYPE "Concrete"  ENERGYDEGFACT 0 SSTYPE "Mander"  STRAINATFC 0.00221914 STRAINATULTIMATE 0.005 FINALSLOPE -0.1 IOTENSION 0.01 LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.003 LSCOMPRESSION 0.006 CPCOMPRESSION 0.015 \n'
    )
    f.write('  MATERIAL  "C-fc350"    TYPE "Concrete"    WEIGHTPERVOLUME 0 \n')
    f.write(
        '  MATERIAL  "C-fc350"    SYMTYPE "Isotropic"  E 224499.4  U 0.17  A 9.89999989542412E-06 \n'
    )
    f.write('  MATERIAL  "C-fc350"    FC 350 \n')
    f.write('  MATERIAL  "C-fc350"  TIMEDEPCONCCODE "CEBFIP90" \n')
    f.write(
        '  MATERIAL  "C-fc350"  HYSTYPE "Concrete"  ENERGYDEGFACT 0 SSTYPE "Mander"  STRAINATFC 0.00221914 STRAINATULTIMATE 0.005 FINALSLOPE -0.1 IOTENSION 0.01 LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.003 LSCOMPRESSION 0.006 CPCOMPRESSION 0.015 \n'
    )
    f.write('  MATERIAL  "C-fc420"    TYPE "Concrete"    WEIGHTPERVOLUME 0 \n')
    f.write(
        '  MATERIAL  "C-fc420"    SYMTYPE "Isotropic"  E 245926.8  U 0.17  A 9.89999989542412E-06 \n'
    )
    f.write('  MATERIAL  "C-fc420"    FC 420 \n')
    f.write('  MATERIAL  "C-fc420"  TIMEDEPCONCCODE "CEBFIP90" \n')
    f.write(
        '  MATERIAL  "C-fc420"  HYSTYPE "Concrete"  ENERGYDEGFACT 0 SSTYPE "Mander"  STRAINATFC 0.00221914 STRAINATULTIMATE 0.005 FINALSLOPE -0.1 IOTENSION 0.01 LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.003 LSCOMPRESSION 0.006 CPCOMPRESSION 0.015 \n'
    )
    f.write('  MATERIAL  "C-fc490"    TYPE "Concrete"    WEIGHTPERVOLUME 0 \n')
    f.write(
        '  MATERIAL  "C-fc490"    SYMTYPE "Isotropic"  E 265631.3  U 0.17  A 9.89999989542412E-06 \n'
    )
    f.write('  MATERIAL  "C-fc490"    FC 490 \n')
    f.write('  MATERIAL  "C-fc490"  TIMEDEPCONCCODE "CEBFIP90" \n')
    f.write(
        '  MATERIAL  "C-fc490"  HYSTYPE "Concrete"  ENERGYDEGFACT 0 SSTYPE "Mander"  STRAINATFC 0.00221914 STRAINATULTIMATE 0.005 FINALSLOPE -0.1 IOTENSION 0.01 LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.003 LSCOMPRESSION 0.006 CPCOMPRESSION 0.015 \n'
    )
    f.write('  MATERIAL  "C-fc560"    TYPE "Concrete"    WEIGHTPERVOLUME 0 \n')
    f.write(
        '  MATERIAL  "C-fc560"    SYMTYPE "Isotropic"  E 283971.8  U 0.17  A 9.89999989542412E-06 \n'
    )
    f.write('  MATERIAL  "C-fc560"    FC 560 \n')
    f.write('  MATERIAL  "C-fc560"  TIMEDEPCONCCODE "CEBFIP90" \n')
    f.write(
        '  MATERIAL  "C-fc560"  HYSTYPE "Concrete"  ENERGYDEGFACT 0 SSTYPE "Mander"  STRAINATFC 0.00221914 STRAINATULTIMATE 0.005 FINALSLOPE -0.1 IOTENSION 0.01 LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.003 LSCOMPRESSION 0.006 CPCOMPRESSION 0.015 \n'
    )
    f.write('  MATERIAL  "R-SD420W"    TYPE "Rebar"    WEIGHTPERVOLUME 0 \n')
    f.write(
        '  MATERIAL  "R-SD420W"    SYMTYPE "Uniaxial"  E 2040000  A 1.16999999590917E-05 \n'
    )
    f.write('  MATERIAL  "R-SD420W"  FY 4200  FU 5600 FYE 4200  FUE 5600 \n')
    f.write(
        '  MATERIAL  "R-SD420W"  HYSTYPE "Kinematic"  SSTYPE "Simple"  STRAINATHARDENING 0.01 STRAINATULTIMATE 0.09 FINALSLOPE -0.1 IOTENSION 0.01 LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.005 LSCOMPRESSION 0.01 CPCOMPRESSION 0.02 \n'
    )
    f.write('  MATERIAL  "R-SD490W"    TYPE "Rebar"    WEIGHTPERVOLUME 0 \n')
    f.write(
        '  MATERIAL  "R-SD490W"    SYMTYPE "Uniaxial"  E 2040000  A 1.16999999590917E-05 \n'
    )
    f.write('  MATERIAL  "R-SD490W"  FY 5000  FU 6300 FYE 5000  FUE 6300 \n')
    f.write(
        '  MATERIAL  "R-SD490W"  HYSTYPE "Kinematic"  SSTYPE "Simple"  STRAINATHARDENING 0.01 STRAINATULTIMATE 0.09 FINALSLOPE -0.1 IOTENSION 0.01 LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.005 LSCOMPRESSION 0.01 CPCOMPRESSION 0.02 \n'
    )
    f.write('  MATERIAL  "R-SD550W"    TYPE "Rebar"    WEIGHTPERVOLUME 0 \n')
    f.write(
        '  MATERIAL  "R-SD550W"    SYMTYPE "Uniaxial"  E 2040000  A 1.16999999590917E-05 \n'
    )
    f.write('  MATERIAL  "R-SD550W"  FY 5600  FU 7000 FYE 5600  FUE 7000 \n')
    f.write(
        '  MATERIAL  "R-SD550W"  HYSTYPE "Kinematic"  SSTYPE "Simple"  STRAINATHARDENING 0.01 STRAINATULTIMATE 0.09 FINALSLOPE -0.1 IOTENSION 0.01 LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.005 LSCOMPRESSION 0.01 CPCOMPRESSION 0.02 \n'
    )

    # Rebar definitions (no need)

    # Frame Sections
    f.write("$ FRAME SECTIONS\n")
    # x beam
    for beam_name in list(x_beam_dict.keys()):
        floor = str(int(beam_name.split("_")[1])) + "F"
        beam_b = x_beam_size[floor][0]
        beam_d = x_beam_size[floor][1]
        fc = fc_dict[floor]
        fc_name = "C-fc" + str(fc)
        f.write(
            f'  FRAMESECTION  "{beam_name}"  MATERIAL "{fc_name}"  SHAPE "Concrete Rectangular"  D {beam_d} B {beam_b} \n'
        )
        f.write(f'  FRAMESECTION  "{beam_name}"  JMOD 0.001 I2MOD 0.7 I3MOD 0.7 \n')
    # y beam
    for beam_name in list(y_beam_dict.keys()):
        floor = str(int(beam_name.split("_")[1])) + "F"
        beam_b = y_beam_size[floor][0]
        beam_d = y_beam_size[floor][1]
        fc = fc_dict[floor]
        fc_name = "C-fc" + str(fc)
        f.write(
            f'  FRAMESECTION  "{beam_name}"  MATERIAL "{fc_name}"  SHAPE "Concrete Rectangular"  D {beam_d} B {beam_b} \n'
        )
        f.write(f'  FRAMESECTION  "{beam_name}"  JMOD 0.001 I2MOD 0.7 I3MOD 0.7 \n')

    # Inner Column
    for column_name in inner_column_dict.keys():
        floor = str(column_name.split("_")[1]) + "F"
        column_b = inner_column_size[floor][0]
        column_d = inner_column_size[floor][1]
        fc_name = "C-fc" + str(fc_dict[floor])
        f.write(
            f'  FRAMESECTION  "{column_name}"  MATERIAL "{fc_name}"  SHAPE "Concrete Rectangular"  D {column_d} B {column_b} \n'
        )
        f.write(f'  FRAMESECTION  "{column_name}"  JMOD 0.001 I2MOD 0.7 I3MOD 0.7 \n')

    # Outer Column
    for column_name in outer_column_dict.keys():
        floor = str(column_name.split("_")[1]) + "F"
        column_b = outer_column_size[floor][0]
        column_d = outer_column_size[floor][1]
        fc_name = "C-fc" + str(fc_dict[floor])
        f.write(
            f'  FRAMESECTION  "{column_name}"  MATERIAL "{fc_name}"  SHAPE "Concrete Rectangular"  D {column_d} B {column_b} \n'
        )
        f.write(f'  FRAMESECTION  "{column_name}"  JMOD 0.001 I2MOD 0.7 I3MOD 0.7 \n')

    # Concrete section
    f.write("$ CONCRETE SECTIONS\n")
    # x beam
    for beam_name in list(x_beam_dict.keys()):
        floor = str(int(beam_name.split("_")[1])) + "F"
        beam_b = x_beam_size[floor][0]
        beam_d = x_beam_size[floor][1]

        fc = fc_dict[floor]
        if int(fc) >= 420:
            rebar = 490
        else:
            rebar = 420

        top_r_ratio = x_beam_r_ratio[floor][0]
        bot_r_ratio = x_beam_r_ratio[floor][1]
        area = beam_b * beam_d
        A_top = area * top_r_ratio / 100
        A_bot = area * bot_r_ratio / 100
        f.write(
            f'  CONCRETESECTION  "{beam_name}"  LONGBARMATERIAL "R-SD{rebar}W"  CONFINEBARMATERIAL "R-SD{rebar}W"  TYPE "Beam"  COVERTOP 10 COVERBOTTOM 10 ATI {A_top} ABI {A_bot} ATJ {A_top} ABJ {A_bot}  \n'
        )
    # y beam
    for beam_name in list(y_beam_dict.keys()):
        floor = str(int(beam_name.split("_")[1])) + "F"
        beam_b = y_beam_size[floor][0]
        beam_d = y_beam_size[floor][1]

        fc = fc_dict[floor]
        if int(fc) >= 420:
            rebar = 490
        else:
            rebar = 420

        top_r_ratio = y_beam_r_ratio[floor][0]
        bot_r_ratio = y_beam_r_ratio[floor][1]
        area = beam_b * beam_d
        A_top = area * top_r_ratio / 100
        A_bot = area * bot_r_ratio / 100
        f.write(
            f'  CONCRETESECTION  "{beam_name}"  LONGBARMATERIAL "R-SD{rebar}W"  CONFINEBARMATERIAL "R-SD{rebar}W"  TYPE "Beam"  COVERTOP 10 COVERBOTTOM 10 ATI {A_top} ABI {A_bot} ATJ {A_top} ABJ {A_bot}  \n'
        )

    # outer column
    for column_name in outer_column_dict.keys():
        floor = str(column_name.split("_")[1]) + "F"
        column_b = outer_column_size[floor][0]
        column_d = outer_column_size[floor][1]
        fc = fc_dict[floor]

        if int(fc) >= 420:
            rebar = 490
        else:
            rebar = 420
        r_ratio = out_column_r_ratio[floor]
        area = column_b * column_d
        num, single_area = decide_column_rebar_num_and_area(
            int(column_b), float(r_ratio)
        )

        f.write(
            f'  CONCRETESECTION  "{column_name}"  LONGBARMATERIAL "R-SD{rebar}W"  CONFINEBARMATERIAL "R-SD{rebar}W"  TYPE "Column"  PATTERN "R-{num}-{num}"  TRANSREINF "TIES"  DESIGNCHECK "CHECK"  COVER 4 LONGBARAREA {single_area} CONFINEBARAREA 1.267 CONFINEBARSPACING 10 NUMCONFINEBARS3 {num} NUMCONFINEBARS2 {num} \n'
        )
    # inner column
    for column_name in inner_column_dict.keys():
        floor = str(column_name.split("_")[1]) + "F"
        column_b = inner_column_size[floor][0]
        column_d = inner_column_size[floor][1]
        fc = fc_dict[floor]

        if int(fc) >= 420:
            rebar = 490
        else:
            rebar = 420
        r_ratio = inn_column_r_ratio[floor]
        area = column_b * column_d
        num, single_area = decide_column_rebar_num_and_area(
            int(column_b), float(r_ratio)
        )

        f.write(
            f'  CONCRETESECTION  "{column_name}"  LONGBARMATERIAL "R-SD{rebar}W"  CONFINEBARMATERIAL "R-SD{rebar}W"  TYPE "Column"  PATTERN "R-{num}-{num}"  TRANSREINF "TIES"  DESIGNCHECK "CHECK"  COVER 4 LONGBARAREA {single_area} CONFINEBARAREA 1.267 CONFINEBARSPACING 10 NUMCONFINEBARS3 {num} NUMCONFINEBARS2 {num} \n'
        )

    # Point coordinates (int in order from 1)
    point_dict = {}
    point_count = 0
    f.write("$ POINT COORDINATES \n")
    for x_span in range(len(x_grid)):
        x = x_grid[x_span]
        for y_span in range(len(y_grid)):
            point_count += 1
            y = y_grid[y_span]
            point_dict[int(point_count)] = [x, y, x_span, y_span]
            #     point_name = f'1{int(x_span):02d}{int(y_span):02d}'
            f.write(f'  POINT "{int(point_count)}"  {x} {y} \n')

    # Line connnectivities
    column_line_dict = {}
    beam_line_dict = {}
    column_count = 0
    beam_count = 0
    f.write("$ LINE CONNECTIVITIES \n")
    for x_span in range(len(x_grid)):
        x = x_grid[x_span]
        for y_span in range(len(y_grid)):
            y = y_grid[y_span]
            column_count += 1
            #     get point name
            for point_name in point_dict.keys():
                if point_dict[point_name][0] == x and point_dict[point_name][1] == y:
                    current_point_name = point_name

            #     line_c_name = f'C{int(x_span):02d}{int(y_span):02d}'
            line_c_name = f"C{column_count}"
            f.write(
                f'  LINE  "{line_c_name}"  COLUMN  "{current_point_name}"  "{current_point_name}"  1 \n'
            )
            column_line_dict[line_c_name] = [x_span, y_span]

            if x_span != 0:
                beam_count += 1
                #     get former x point name
                former_x = x_grid[x_span - 1]
                for point_name in point_dict.keys():
                    if (
                        point_dict[point_name][0] == former_x
                        and point_dict[point_name][1] == y
                    ):
                        former_x_point_name = point_name

                #     former_x_p_name = f'1{int(x_span)-1:02d}{int(y_span):02d}'
                #     line_x_b_name = f'B8{int(x_span)-1:02d}{int(y_span):02d}{int(x_span):02d}{int(y_span):02d}'
                line_x_b_name = f"B{beam_count}"
                f.write(
                    f'  LINE  "{line_x_b_name}"  BEAM  "{former_x_point_name}"  "{current_point_name}"  0 \n'
                )
                beam_line_dict[line_x_b_name] = [x_span - 1, y_span, x_span, y_span]
            if y_span != 0:
                beam_count += 1
                former_y = y_grid[y_span - 1]
                for point_name in point_dict.keys():
                    if (
                        point_dict[point_name][0] == x
                        and point_dict[point_name][1] == former_y
                    ):
                        former_y_point_name = point_name
                #     former_y_p_name = f'1{int(x_span):02d}{int(y_span)-1:02d}'
                #     line_y_b_name = f'B8{int(x_span):02d}{int(y_span)-1:02d}{int(x_span):02d}{int(y_span):02d}'
                line_y_b_name = f"B{beam_count}"
                f.write(
                    f'  LINE  "{line_y_b_name}"  BEAM  "{former_y_point_name}"  "{current_point_name}"  0 \n'
                )
                beam_line_dict[line_y_b_name] = [x_span, y_span - 1, x_span, y_span]

    # Point Assigns
    f.write("$ POINT ASSIGNS\n")
    for story_num in range(len(z_grid)):
        for point_name in point_dict.keys():
            story_name = str(story_num + 1) + "F"
            x_span = point_dict[point_name][2]
            y_span = point_dict[point_name][3]
            if story_num == 0:
                load_per_unit_area = base_load_per_area
                t_a_load = (
                    tributary_area_load(
                        x_span,
                        y_span,
                        x_grid,
                        y_grid,
                        z_grid,
                        load_per_unit_area,
                        story_name,
                        x_beam_size,
                        y_beam_size,
                        outer_column_size,
                        inner_column_size,
                    )
                    / 980.665
                )
                f.write(
                    f'  POINTASSIGN  "{point_name}"  "{story_name}"  RESTRAINT "UX UY UZ RX RY RZ"   MASSUXUY {t_a_load}  USERJOINT  "Yes"  \n'
                )  # 0F restraint 1,1,1,1,1,1
            else:
                load_per_unit_area = load_per_area
                t_a_load = (
                    tributary_area_load(
                        x_span,
                        y_span,
                        x_grid,
                        y_grid,
                        z_grid,
                        load_per_unit_area,
                        story_name,
                        x_beam_size,
                        y_beam_size,
                        outer_column_size,
                        inner_column_size,
                    )
                    / 980.665
                )
                f.write(
                    f'  POINTASSIGN  "{point_name}"  "{story_name}"  DIAPH "D1"  MASSUXUY {t_a_load}  USERJOINT  "Yes"   \n'
                )  # other floors no restraint  and add to D1 diaphragm

    # Line Assigns
    f.write("$ LINE ASSIGNS\n")
    # x beam
    for beam_name in list(x_beam_dict.keys()) + list(y_beam_dict.keys()):
        floor = str(int(beam_name.split("_")[1])) + "F"
        x1 = int(beam_name.split("_")[2])
        y1 = int(beam_name.split("_")[3])
        x2 = int(beam_name.split("_")[4])
        y2 = int(beam_name.split("_")[5])
        for beam_l_name in beam_line_dict.keys():
            if (
                beam_line_dict[beam_l_name][0] == x1
                and beam_line_dict[beam_l_name][1] == y1
                and beam_line_dict[beam_l_name][2] == x2
                and beam_line_dict[beam_l_name][3] == y2
            ):
                line_b_name = beam_l_name
        #     line_b_name = f'B8{int(x1):02d}{int(y1):02d}{int(x2):02d}{int(y2):02d}'
        f.write(
            f'  LINEASSIGN  "{line_b_name}"  "{floor}"  SECTION "{beam_name}"  CARDINALPT 8  MAXSTASPC 50 AUTOMESH "YES"  MESHATINTERSECTIONS "YES"  FLOORMESH "Yes"  \n'
        )
    # Column
    for column_name in list(outer_column_dict.keys()) + list(inner_column_dict.keys()):
        floor = str(int(column_name.split("_")[1]) + 1) + "F"
        x1 = int(column_name.split("_")[2])
        y1 = int(column_name.split("_")[3])
        for column_l_name in column_line_dict.keys():
            if (
                column_line_dict[column_l_name][0] == x1
                and column_line_dict[column_l_name][1] == y1
            ):
                line_c_name = column_l_name
            #     print(floor,line_c_name)
        #     line_c_name = f'C9{int(x1):02d}{int(y1):02d}'
        f.write(
            f'  LINEASSIGN  "{line_c_name}"  "{floor}"  SECTION "{column_name}"  MINNUMSTA 3 AUTOMESH "YES"  MESHATINTERSECTIONS "YES"  \n'
        )

    # load patterns
    f.write("$ LOAD PATTERNS\n")
    f.write('  LOADPATTERN "Dead"  TYPE  "Dead"  SELFWEIGHT  1\n')


def get_clear_beam_length(
    beam_sec: str,
    beam_assigns,
    column_assigns,
    beam_lines,
    column_lines,
    col_con_sec,
    beam_length,
):
    for beam_list in beam_assigns:
        if beam_list[2] == beam_sec:
            # print(beam_sec)
            beam_line = beam_list[0]
            ori_beam_length = float(beam_length[beam_line])
            floor = beam_list[1]
            former_floor = str(int(floor.replace("F", "")) - 1) + "F"
            point1 = beam_lines[beam_line][0]  # get the point name of beam two end
            point2 = beam_lines[beam_line][1]  # get the point name of beam two end
            for col in column_lines.keys():
                if column_lines[col] == point1:
                    col1 = col  # find the column line name at the former extracted point of beams two end

                    for col_list in column_assigns:
                        if col_list[0] == col1 and col_list[1] == former_floor:
                            col_sec1 = col_list[2]
                            col_d1 = float(col_con_sec[col_sec1][12])

                if column_lines[col] == point2:
                    col2 = col  # find the column line name at the former extracted point of beams two end
                    for col_list in column_assigns:
                        if col_list[0] == col2 and col_list[1] == former_floor:
                            col_sec2 = col_list[2]
                            col_d2 = float(col_con_sec[col_sec2][12])
            if floor == "1F":
                l = ori_beam_length
            else:
                l = ori_beam_length - col_d1 / 2 - col_d2 / 2

    return l


def get_clear_col_length(
    label: str,
    floor: str,
    height: int,
    column_lines,
    beam_lines,
    beam_assigns,
    beam_con_sec,
):

    point = column_lines[label][0]  # get the point name of column member end
    beams_d1 = []
    beams_d2 = [0, 0]
    current_floor = str(int(str(floor).replace("F", "")) + 1) + "F"
    lower_floor = str(int(str(floor).replace("F", ""))) + "F"
    for beam in beam_lines.keys():
        if beam_lines[beam][0] == point or beam_lines[beam][1] == point:
            for beam_list in beam_assigns:
                if beam_list[0] == beam and beam_list[1] == current_floor:
                    beam_sec = beam_list[2]
                    beams_d1 += [float(beam_con_sec[beam_sec][7])]
                if beam_list[0] == beam and beam_list[1] == lower_floor:
                    beam_sec = beam_list[2]
                    beams_d2 += [float(beam_con_sec[beam_sec][7])]
    # print(height)
    d = (max(beams_d1) + max(beams_d2)) / 2
    hn = height - d

    return hn
