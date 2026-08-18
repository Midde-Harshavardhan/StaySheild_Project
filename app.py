from flask import Flask, render_template
from load_data import load_data, get_data_summary

import os
import runpy
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


app = Flask(__name__)


@app.route("/")
def index():

    return render_template(
        "index.html",
        active="none",
        summary=None,
        eda_images=[],
        error=None
    )


@app.route("/data-loading")
def data_loading():

    summary = None
    error = None

    try:

        df = load_data()

        summary = get_data_summary(df)

    except FileNotFoundError as e:

        error = str(e)

    except Exception as e:

        error = f"Unexpected error: {e}"

    return render_template(
        "index.html",
        active="data-loading",
        summary=summary,
        eda_images=[],
        error=error
    )


@app.route("/eda")
def eda():

    error = None
    eda_images = []

    try:

        # Folder where EDA graphs will be stored
        output_folder = os.path.join(
            app.static_folder,
            "eda"
        )

        os.makedirs(
            output_folder,
            exist_ok=True
        )


        # Remove old EDA images
        for filename in os.listdir(output_folder):

            file_path = os.path.join(
                output_folder,
                filename
            )

            if os.path.isfile(file_path):

                os.remove(file_path)


        # Counter for graphs
        graph_number = 0


        # Save the current matplotlib figure
        # instead of opening a separate window

        def save_current_figure(*args, **kwargs):

            nonlocal graph_number

            graph_number += 1

            filename = f"eda_{graph_number}.png"

            filepath = os.path.join(
                output_folder,
                filename
            )

            plt.savefig(
                filepath,
                bbox_inches="tight"
            )

            eda_images.append(
                filename
            )


        # Temporarily replace plt.show()
        original_show = plt.show

        plt.show = save_current_figure


        try:

            # Run YOUR existing EDA code
            runpy.run_path(
                "eda.py",
                run_name="__main__"
            )

        finally:

            # Restore matplotlib show
            plt.show = original_show

            plt.close("all")


    except FileNotFoundError as e:

        error = str(e)

    except Exception as e:

        error = f"EDA Error: {e}"


    return render_template(
        "index.html",
        active="eda",
        summary=None,
        eda_images=eda_images,
        error=error
    )


if __name__ == "__main__":

    app.run(debug=True)