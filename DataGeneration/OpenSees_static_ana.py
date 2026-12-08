import openseespy.opensees as op
import generate_OpenSees
import generate_xlsx_e2k
import pandas as pd
import os
import json

# gravity stage (opt-in, run(gravity=True)): load pattern tag and number of load-control steps
GRAVITY_PATTERN_TAG = 1001
GRAVITY_STEPS = 10


def _read_grid(grid_file):
    return [int(v) for v in open(grid_file, "r").read().split(" ") if v != ""]


def gravity_nodal_loads(tar_dir, load_per_area, base_load_per_area):
    """Downward nodal gravity load (kgf) at every *_000 node.

    The same tributary load that defines the nodal mass in generate_OpenSees.OP_nodes
    (mass = load / 980.665; floor 1 uses base_load_per_area) and the column axial force Pn in
    calculate_PH: generate_xlsx_e2k.tributary_area_load with the same arguments. Units: kgf, cm
    (load_per_area in kgf/cm^2; 0.10 kgf/cm^2 = 1 tf/m^2 = 9.81 kPa, plus member self-weight).
    """
    structure_dir = tar_dir + "/Structure"
    section_dir = tar_dir + "/Section"
    x_grid = _read_grid(structure_dir + "/x_grid.txt")
    y_grid = _read_grid(structure_dir + "/y_grid.txt")
    z_grid = _read_grid(structure_dir + "/z_grid.txt")
    sizes = {}
    for name in ["x_beam_size", "y_beam_size", "out_column_size", "inn_column_size"]:
        with open(f"{section_dir}/{name}.txt", newline="") as jsonfile:
            sizes[name] = json.load(jsonfile)
    with open(structure_dir + "/ph_node.txt", newline="") as jsonfile:
        node_dict = json.load(jsonfile)

    loads = {}
    for node in node_dict.keys():
        parts = node.split("_")
        if parts[-1] != "000":
            continue
        floor = int(parts[1])
        load = base_load_per_area if floor == 1 else load_per_area
        loads[node] = generate_xlsx_e2k.tributary_area_load(
            int(parts[2]),
            int(parts[3]),
            x_grid,
            y_grid,
            z_grid,
            load,
            str(floor) + "F",
            sizes["x_beam_size"],
            sizes["y_beam_size"],
            sizes["out_column_size"],
            sizes["inn_column_size"],
        )
    return loads


def triangle_level_forces(tar_dir, x_total, y_total, load_per_area, base_load_per_area):
    """Inverted-triangle lateral forces at the rigid-diaphragm master node of every level above
    the base: F_j = F_total * w_j h_j / sum_k(w_k h_k), w_j = sum of gravity_nodal_loads over the
    level's *_000 nodes (the load that defines the mass), h_j = height of level j above the base.
    The master nodes sit at the plan centre (= weight centroid; checked on all stored frames).
    Returns {master node name: [node tag, Fx, Fy, w_j, h_j]}."""
    z_grid = [float(v) for v in open(tar_dir + "/Structure/z_grid.txt").read().split(" ") if v != ""]
    with open(tar_dir + "/Structure/m_node.txt", newline="") as jsonfile:
        master_node_dict = json.load(jsonfile)
    loads = gravity_nodal_loads(tar_dir, load_per_area, base_load_per_area)
    w = {}
    for node, load in loads.items():
        floor = int(node.split("_")[1])
        w[floor] = w.get(floor, 0.0) + load
    levels = {}
    for name, v in master_node_dict.items():
        floor = int(name.split("_")[1])
        levels[name] = (int(v[3]), w[floor], z_grid[floor - 1] - z_grid[0])
    total = sum(wj * hj for _, wj, hj in levels.values())
    return {name: [tag, x_total * wj * hj / total, y_total * wj * hj / total, wj, hj]
            for name, (tag, wj, hj) in levels.items()}


def apply_gravity(node_dict, gravity_loads, steps=GRAVITY_STEPS):
    """Gravity stage: nodal loads -Z, load control in `steps` steps, then loads held constant and
    time reset (loadConst -time 0). Returns the op.analyze status (0 = converged)."""
    op.timeSeries("Linear", GRAVITY_PATTERN_TAG)
    op.pattern("Plain", GRAVITY_PATTERN_TAG, GRAVITY_PATTERN_TAG)
    for node, load in gravity_loads.items():
        op.load(int(node_dict[node][0]), 0, 0, -1 * load, 0, 0, 0)
    op.system("UmfPack")
    op.constraints("Transformation")
    op.numberer("RCM")
    op.test("EnergyIncr", 1e-8, 200)
    op.algorithm("Newton", 200)
    op.integrator("LoadControl", 1 / steps)
    op.analysis("Static")
    status = op.analyze(steps)
    op.loadConst("-time", 0.0)
    op.wipeAnalysis()
    return status


def run_static_analysis(
    tar_dir,
    element_dicts,
    node_dict,
    x_lateral_loads,
    y_lateral_loads,
    vertical_loads,
    ana_num,
    master_node_dict,
    load_per_area,
    base_load_per_area,
    ph_or_not=False,
    gravity_loads=None,
    beam_hinge_fix=False,
    master_loads=None,
):
    # gravity_loads: {node name: downward load (kgf)}; None/empty = no gravity stage (as before)
    # beam_hinge_fix: nonlinear model only, see generate_OpenSees.OP_elements
    # master_loads: {node tag: (Fx, Fy)} extra lateral loads in the same pattern (None = none)
    # check number of each loads have same number of nodes
    modal_or_not = "no"
    dynamic_or_not = "no"

    op.wipe()

    if ph_or_not:
        generate_OpenSees.generate_OP(
            str(tar_dir),
            load_per_area,
            base_load_per_area,
            "no",
            modal_or_not,
            dynamic_or_not,
            beam_hinge_fix=beam_hinge_fix,
        )
    else:
        if beam_hinge_fix:
            raise ValueError("beam_hinge_fix needs the nonlinear model (ph_or_not=True)")
        generate_OpenSees.generate_OP_no_PH(
            str(tar_dir),
            load_per_area,
            base_load_per_area,
            modal_or_not,
            dynamic_or_not,
        )

    if gravity_loads:
        if apply_gravity(node_dict, gravity_loads) != 0:
            print("gravity analysis failed")
            return None

    # # Set the gravity loads to be constant & reset the time in the domain
    op.loadConst("-time", 0.0)
    # Create a Plain load pattern with a Linear TimeSeries
    op.timeSeries("Linear", int(ana_num) + 1)
    op.pattern("Plain", int(ana_num) + 1, int(ana_num) + 1)

    # # add nodal load
    for node in node_dict.keys():
        if (
            node in x_lateral_loads.keys()
            or node in y_lateral_loads.keys()
            or node in vertical_loads.keys()
        ):
            node_tag = node_dict[node][0]
            # print(f'node: {node}, node_tag: {node_tag}')
            x_lateral_load = x_lateral_loads.get(node, 0)
            y_lateral_load = y_lateral_loads.get(node, 0)
            vertical_load = vertical_loads.get(node, 0)
            # print(f'node: {node}, node_tag: {node_tag}, x_lateral_loads: {x_lateral_loads[node]}, y_lateral_loads: {y_lateral_loads[node]}, vertical_loads: {vertical_loads[node]}')
            op.load(
                int(node_tag),
                x_lateral_load,
                y_lateral_load,
                -1 * vertical_load,
                0,
                0,
                0,
            )
            # op.load(int(node_tag), x_lateral_loads[node], y_lateral_loads[node], -1*vertical_loads[node],0,0,0)
    if master_loads:
        for node_tag, (fx, fy) in master_loads.items():
            op.load(int(node_tag), fx, fy, 0, 0, 0, 0)

    # # Set some parameters
    # # Create the system of equation, a sparse solver with partial pivoting
    op.system("UmfPack")

    # Create the constraint handler, the transformation method
    op.constraints("Transformation")

    # Create the DOF numberer, the reverse Cuthill-McKee algorithm
    op.numberer("RCM")

    # Create the convergence test, the norm of the residual with a tolerance of
    op.test("EnergyIncr", 1e-8, 200)

    # Create the solution algorithm, a Newton-Raphson algorithm
    # op.algorithm('KrylovNewton', 200)
    op.algorithm("Newton", 200)

    # Create the integration scheme, the LoadControl scheme using steps of 0.1
    op.integrator("LoadControl", 0.001)

    # Create the analysis object
    op.analysis("Static")

    # perform the static analysis, requires 10 steps to reach the load level
    success = op.analyze(1000)

    if success != 0:
        return None

    # get the results
    # get the displacement of master nodes
    master_node_disp_dict = {}
    for m_node in master_node_dict.keys():
        m_node_tag = master_node_dict[m_node][3]
        floor = m_node.split("_")[1]

        m_node_disp = op.nodeDisp(m_node_tag)
        master_node_disp_dict[m_node] = [m_node_disp[0], m_node_disp[1]]

    # get the displacement of all nodes
    node_disp_dict = {}
    for node in node_dict.keys():
        if node.split("_")[-1] != "000":
            continue

        node_tag = int(node_dict[node][0])
        # print(f'node: {node}, node_tag: {node_tag}')
        node_disp = op.nodeDisp(node_tag)
        node_disp_dict[node] = [node_disp[0], node_disp[1]]

    # get the force results
    inn_column_tag_list = []
    out_column_tag_list = []
    x_beam_tag_list = []
    y_beam_tag_list = []

    out_column_dict = element_dicts[0]
    inn_column_dict = element_dicts[1]
    x_beam_dict = element_dicts[2]
    y_beam_dict = element_dicts[3]

    for column_name in out_column_dict.keys():
        column_tag = int(out_column_dict[column_name][6])
        num = column_name.split("_")[-1]
        if column_tag not in out_column_tag_list:
            out_column_tag_list += [column_tag]

    # outer column
    # force
    col = ["dof"]
    col += [str(i) for i in out_column_tag_list]
    out_column_force_df = pd.DataFrame(columns=col)
    out_column_force_df["dof"] = [1, 2, 3, 4, 5, 6]

    for column_name in inn_column_dict.keys():
        column_tag = int(inn_column_dict[column_name][6])
        num = column_name.split("_")[-1]

        if column_tag not in inn_column_tag_list:
            inn_column_tag_list += [column_tag]

    # inner column
    # force
    col = ["dof"]
    col += [str(i) for i in inn_column_tag_list]
    inn_column_force_df = pd.DataFrame(columns=col)
    inn_column_force_df["dof"] = [1, 2, 3, 4, 5, 6]

    # xbeam
    for xbeam_name in x_beam_dict.keys():
        xbeam_tag = int(x_beam_dict[xbeam_name][6])
        num = xbeam_name.split("_")[-1]
        x_beam_tag_list += [xbeam_tag]
    # x beam
    # force
    col = ["dof"]
    col += [str(i) for i in x_beam_tag_list]
    x_beam_force_df = pd.DataFrame(columns=col)
    x_beam_force_df["dof"] = [1, 2, 3, 4, 5, 6]

    for ybeam_name in y_beam_dict.keys():
        ybeam_tag = int(y_beam_dict[ybeam_name][6])
        num = ybeam_name.split("_")[-1]
        y_beam_tag_list += [ybeam_tag]

    # y beam
    # force
    col = ["dof"]
    col += [str(i) for i in y_beam_tag_list]
    y_beam_force_df = pd.DataFrame(columns=col)
    y_beam_force_df["dof"] = [1, 2, 3, 4, 5, 6]

    # record force to dataframe
    for column_tag in out_column_tag_list:
        # force = op.eleResponse(column_tag, 'basicForce')
        force = op.eleResponse(column_tag, "force")
        force = [force[0], force[1], force[2], force[3], force[4], force[5]]
        out_column_force_df[str(column_tag)] = force

    for column_tag in inn_column_tag_list:
        # force = op.eleResponse(column_tag, 'basicForce')
        force = op.eleResponse(column_tag, "force")
        force = [force[0], force[1], force[2], force[3], force[4], force[5]]
        inn_column_force_df[str(column_tag)] = force

    for xbeam_tag in x_beam_tag_list:
        # force = op.eleResponse(xbeam_tag, 'basicForce')
        force = op.eleResponse(xbeam_tag, "force")
        # print(xbeam_tag,'force:',force)
        force = [force[0], force[1], force[2], force[3], force[4], force[5]]
        x_beam_force_df[str(xbeam_tag)] = force

    for ybeam_tag in y_beam_tag_list:
        # force = op.eleResponse(ybeam_tag, 'basicForce')
        force = op.eleResponse(ybeam_tag, "force")
        force = [force[0], force[1], force[2], force[3], force[4], force[5]]

        y_beam_force_df[str(ybeam_tag)] = force

    return (
        node_disp_dict,
        master_node_disp_dict,
        out_column_force_df,
        inn_column_force_df,
        x_beam_force_df,
        y_beam_force_df,
    )


def run(
    tar_dir,
    x_load,
    y_load,
    base_load_per_area=0.1,
    load_per_area=0.1,
    ph_or_not=False,
    gravity=False,
    roof_fix=False,
    beam_hinge_fix=False,
    lateral="roof",
):
    # gravity=True: before the lateral loads, apply the tributary gravity load that defines the
    # nodal mass and the hinge Pn (gravity_nodal_loads), hold it constant, then load laterally.
    # roof_fix=True: lateral loads on the true roof (node floor index len(z_grid), top z); the
    #   original code loads floor len(z_grid) - 1, one floor below the roof.
    # beam_hinge_fix=True: beam hinges act in strong-axis bending (nonlinear model only).
    # lateral="triangle": inverted-triangle forces at the level master nodes
    #   (triangle_level_forces, totals x_load / y_load) instead of the roof boundary loads.
    # All False / "roof" (default): unchanged.
    if lateral not in ("roof", "triangle"):
        raise ValueError(f"lateral must be 'roof' or 'triangle', got {lateral!r}")
    if lateral == "triangle" and roof_fix:
        raise ValueError("roof_fix applies to the roof loading only")

    # 1. get the strucutre information
    # 1.1 get structure frame
    x_grid_file = tar_dir + "/Structure/x_grid.txt"
    x_grid_open = open(x_grid_file, "r").read()
    x_grid = x_grid_open.split(" ")
    pop_list = []
    for j in range(len(x_grid)):
        if x_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        x_grid.pop(i)

    y_grid_file = tar_dir + "/Structure/y_grid.txt"
    y_grid_open = open(y_grid_file, "r").read()
    y_grid = y_grid_open.split(" ")
    pop_list = []
    for j in range(len(y_grid)):
        if y_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        y_grid.pop(i)

    z_grid_file = tar_dir + "/Structure/z_grid.txt"
    z_grid_open = open(z_grid_file, "r").read()
    z_grid = z_grid_open.split(" ")
    pop_list = []
    for j in range(len(z_grid)):
        if z_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        z_grid.pop(i)

    x_grid = [float(i) for i in x_grid]
    y_grid = [float(i) for i in y_grid]
    z_grid = [float(i) for i in z_grid]

    # 1.2 get elemetn information
    out_column_file = tar_dir + "/Structure/outer_column.txt"
    inn_column_file = tar_dir + "/Structure/inner_column.txt"
    x_beam_file = tar_dir + "/Structure/x_beam.txt"
    y_beam_file = tar_dir + "/Structure/y_beam.txt"

    with open(out_column_file, newline="") as jsonfile:
        out_column_dict = json.load(jsonfile)
    with open(inn_column_file, newline="") as jsonfile:
        inn_column_dict = json.load(jsonfile)
    with open(x_beam_file, newline="") as jsonfile:
        x_beam_dict = json.load(jsonfile)
    with open(y_beam_file, newline="") as jsonfile:
        y_beam_dict = json.load(jsonfile)

    element_dicts = (out_column_dict, inn_column_dict, x_beam_dict, y_beam_dict)

    # 1.3 get node information
    ph_node_file = tar_dir + "/Structure/ph_node.txt"
    with open(ph_node_file, newline="") as jsonfile:
        node_dict = json.load(jsonfile)

    # 1.4 get master node information
    master_node_dir = tar_dir + "/Structure/m_node.txt"
    with open(master_node_dir, newline="") as jsonfile:
        master_node_dict = json.load(jsonfile)

    # 2. apply the load for both direction
    load_floor = len(z_grid) if roof_fix else len(z_grid) - 1
    # 2.1 x direction load
    x_lateral_loads = {}
    for y_num in range(len(y_grid)):
        node = (
            "N_"
            + str(load_floor)
            + "_"
            + str(len(x_grid) - 1)
            + "_"
            + str(y_num)
            + "_000"
        )
        x_lateral_loads[node] = x_load / len(y_grid)
    # 2.2 y direction load
    y_lateral_loads = {}
    for x_num in range(len(x_grid)):
        node = (
            "N_"
            + str(load_floor)
            + "_"
            + str(x_num)
            + "_"
            + str(len(y_grid) - 1)
            + "_000"
        )
        y_lateral_loads[node] = y_load / len(x_grid)
    vertical_loads = {}
    master_loads = None
    if lateral == "triangle":
        x_lateral_loads, y_lateral_loads = {}, {}
        master_loads = {
            v[0]: (v[1], v[2])
            for v in triangle_level_forces(
                tar_dir, x_load, y_load, load_per_area, base_load_per_area
            ).values()
        }
    gravity_loads = (
        gravity_nodal_loads(tar_dir, load_per_area, base_load_per_area)
        if gravity
        else None
    )
    # print('x_lateral_loads \n',x_lateral_loads)
    # print('y_lateral_loads \n',y_lateral_loads)
    # print('vertical_loads \n',vertical_loads)
    results = run_static_analysis(
        tar_dir,
        element_dicts,
        node_dict,
        x_lateral_loads,
        y_lateral_loads,
        vertical_loads,
        1,
        master_node_dict,
        load_per_area,
        base_load_per_area,
        ph_or_not,
        gravity_loads,
        beam_hinge_fix,
        master_loads,
    )

    if results == None:
        print("static analysis failed")
        return
    (
        node_disp_dict,
        master_node_disp_dict,
        out_column_force_df,
        inn_column_force_df,
        x_beam_force_df,
        y_beam_force_df,
    ) = results

    # save the results to csv file
    static_results_dir = tar_dir + "/Results/static_ana"
    os.makedirs(static_results_dir, exist_ok=True)

    out_column_force_df.to_csv(
        static_results_dir + "/out_column_force.csv", index=False
    )
    inn_column_force_df.to_csv(
        static_results_dir + "/inn_column_force.csv", index=False
    )

    x_beam_force_df.to_csv(static_results_dir + "/x_beam_force.csv", index=False)
    y_beam_force_df.to_csv(static_results_dir + "/y_beam_force.csv", index=False)

    # save the node displacement to csv file
    master_node_disp_df = pd.DataFrame.from_dict(
        master_node_disp_dict, orient="index", columns=["x_disp", "y_disp"]
    )
    master_node_disp_df.index.name = "master_node"
    master_node_disp_df.reset_index(inplace=True)
    master_node_disp_df.to_csv(
        static_results_dir + "/master_node_disp.csv", index=False
    )

    node_disp_df = pd.DataFrame.from_dict(
        node_disp_dict, orient="index", columns=["x_disp", "y_disp"]
    )
    node_disp_df.index.name = "node"
    node_disp_df.reset_index(inplace=True)
    node_disp_df.to_csv(static_results_dir + "/node_disp.csv", index=False)

    # write 'finish_dynamic.txt' to tar_dir
    finish_file = tar_dir + "/Results/finish_static.txt"
    with open(finish_file, "w") as f:
        f.write("finish static analysis\n")
        f.write("x_load: " + str(x_load) + "(kgf)\n")
        f.write("y_load: " + str(y_load) + "(kgf)\n")
        if lateral == "triangle":
            f.write("lateral: inverted triangle at the level master nodes\n")
        if roof_fix:
            f.write(f"roof_fix: lateral loads at node floor {load_floor}\n")
        if beam_hinge_fix:
            f.write("beam_hinge_fix: beam hinges on strong-axis bending (dir 5)\n")
        if gravity:
            f.write(
                f"gravity: load_per_area {load_per_area}, base_load_per_area "
                f"{base_load_per_area} (kgf/cm2), total {sum(gravity_loads.values())}(kgf)\n"
            )
    return


if __name__ == "__main__":
    # Example usage
    tar_dir = "/path/to/raw_frames/test/model11_ph_10000"

    kN = 101.9716  # 1kN = 101.9716213 kgf
    x_load = 10000 * kN  # 50kN - 200 kN
    y_load = 10000 * kN  # 50kN - 200 kN
    run(
        tar_dir,
        x_load,
        y_load,
        base_load_per_area=0.1,
        load_per_area=0.1,
        ph_or_not=True,
    )
