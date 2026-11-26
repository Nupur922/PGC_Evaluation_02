
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

using namespace std;

void cpu_softmax(const vector<float>& input,
                 vector<float>& output,
                 int rows, int cols) {

    for (int r = 0; r < rows; r++) {

        int offset = r * cols;

        // Find maximum value in the row
        float max_val = input[offset];

        for (int c = 1; c < cols; c++) {
            max_val = max(max_val, input[offset + c]);
        }

        // Calculate exponential values
        float sum = 0.0f;

        for (int c = 0; c < cols; c++) {
            output[offset + c] =
                expf(input[offset + c] - max_val);

            sum += output[offset + c];
        }

        // Normalize
        for (int c = 0; c < cols; c++) {
            output[offset + c] /= sum;
        }
    }
}

int main() {

    int rows = 4;
    int cols = 4;

    vector<float> input = {
        1, 2, 3, 4,
        2, 3, 4, 5,
        1, 1, 1, 1,
        4, 3, 2, 1
    };

    vector<float> output(rows * cols);

    cpu_softmax(input, output, rows, cols);

    cout << "CPU Softmax Output:\n";

    for (int r = 0; r < rows; r++) {
        float row_sum = 0.0f;

        for (int c = 0; c < cols; c++) {
            float value = output[r * cols + c];

            cout << value << " ";
            row_sum += value;
        }

        cout << " | Sum = " << row_sum << endl;
    }

    return 0;
}
