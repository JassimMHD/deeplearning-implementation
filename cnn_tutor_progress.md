resume from:                                                                                                                                                                                     
    === SOCRATIC TUTOR SAVE STATE ===                                                                                                                                                                
    Skill file: C:\Users\PC\Desktop\CNN\skills\SKILL.md                                                                                                                                              
    Topic: Convolutional Neural Networks                                                                                                                                                             
    Target: 4/5 on every subskill (including Branch 7a-7f and 8), then a final mixed assessment                                                                                                      
    Saved: 2026-11-29 04:12                                                                                                                                                                          
                                                                                                                                                                                                     
    LEVELS: 0 unaware | 1 heard of it | 2 can follow along | 3 can do with help                                                                                                                      
            4 can do independently | 5 can teach it / handle edge cases                                                                                                                              
                                                                                                                                                                                                     
    SKILL MAP (Two-Level)                                                                                                                                                                            
    -----------------------------------------------------------------                                                                                                                                
    P1 Images as numbers          [████████░░]  4/5  * independent                                                                                                                                   
    P2 What a neuron does         [████████░░]  4/5  * independent                                                                                                                                   
    1  Why CNNs exist             [██████░░░░]  3/5                                                                                                                                                  
    2  Convolution operation      [██████░░░░]  3/5                                                                                                                                                  
    3  Stride/padding/out size    [████████░░]  4/5  * independent                                                                                                                                   
    4  Channels & filters         [████████░░]  4/5  * independent                                                                                                                                   
    5  Pooling                    [██████░░░░]  3/5                                                                                                                                                  
    6  Stacking & nonlinearity    [██████░░░░]  3/5                                                                                                                                                  
    7  Forward & backprop (code)  [███░░░░░░░]  1/5  <- expanded below                                                                                                                               
    8  Classic/modern nets        [░░░░░░░░░░]  0/5  (paused)                                                                                                                                        
    -----------------------------------------------------------------                                                                                                                                
                                                                                                                                                                                                     
    Branch 7: Forward & Backprop from Scratch (Python 3.12 available)                                                                                                                                
    -----------------------------------------------------------------                                                                                                                                
    7a 1-neuron forward + loss    [██████░░░░]  3/5                                                                                                                                                  
    7b Gradient & weight update   [██████░░░░]  3/5                                                                                                                                                  
    7c Chain rule (2 layers+ReLU) [░░░░░░░░░░]  0/5  <- current focus                                                                                                                                
    7d Full FC layer (code)       [░░░░░░░░░░]  0/5                                                                                                                                                  
    7e Conv2D + MaxPool backprop  [░░░░░░░░░░]  0/5                                                                                                                                                  
    7f Mini CNN training loop     [░░░░░░░░░░]  0/5                                                                                                                                                  
    -----------------------------------------------------------------                                                                                                                                
                                                                                                                                                                                                     
    WHAT WE'VE COVERED:                                                                                                                                                                              
    - P1 (4/5), P2 (4/5), 1-2 (3/5), 3 (4/5), 4 (4/5), 5-6 (3/5): All core CNN geometry, parameter counts, pooling, ReLU, receptive field, and feature hierarchy covered.                            
    - Branch 7 (Python from scratch):                                                                                                                                                                
      * 7a (3/5): Taught 3-step forward pass (`y_pred = w*x + b`, `error = y_pred - y_true`, `loss = error**2`), why squaring creates a 0-bottom score, solved for `w` that makes `loss = 0`, and    
      user wrote the 3 Python lines from scratch.                                                                                                                                                    
      * 7b (3/5): Taught Gradient Descent from scratch using the U-shaped bowl visual (left wall = negative slope -> increase w; right wall = positive slope -> decrease w; bottom = 0 -> stop),     
      learning rate `lr`, where `grad_b = 2 * error` and `grad_w = (2 * error) * x` come from, and user wrote the 4 Python lines (`grad_b`, `grad_w`, `w`, `b` updates). Ran an 8-step loop showing  
      `loss` drop from 9.0 to 0.0005.                                                                                                                                                                
      * 7c (0/5, started Part 1): Introduced 2-layer chain (`x -> z1 = w1*x+b1 -> a1 = ReLU(z1) -> y_pred = w2*a1+b2 -> loss`) and the Chain Rule / "Partner Rule" at Layer 2 (`grad_b2 = 2 * error`,
      `grad_w2 = grad_b2 * a1`, `grad_a1 = grad_b2 * w2`). Next in 7c (Part 2): passing `grad_a1` backward through ReLU (`grad_z1`) and into Layer 1 (`grad_b1`, `grad_w1`), then writing the 2-layer
      Python backprop code.                                                                                                                                                                          
    - 8 (0/5, paused): Resume after Branch 7a-7f is finished.                                                                                                                                        
                                                                                                                                                                                                     
    USER PROFILE & TEACHING NOTES:                                                                                                                                                                   
    - Beginner with limited English; responds best to visual ASCII diagrams (like the U-shaped bowl), simple tables, and step-by-step derivations before any equation is introduced. Never jump      
    straight to formulas without showing the intuition first.                                                                                                                                        
    - Strictly ONE question per turn. Never bump a skill level on the map before actually teaching and testing it.                                                                                   
                                                                                                                                                                                                     
    PENDING SPACED REVIEWS (for 3/5 -> 4/5):                                                                                                                                                         
    - 1, 2, 4 (re-check), 5, 6, 7a, 7b.                                                                                                                                                              
                                                                                                                                                                                                     
    OPEN QUESTION (answer this when you resume):                                                                                                                                                     
    In our 2-layer network (`y_pred = w2 * a1 + b2`), suppose after the forward pass Layer 1's output is `a1 = 3`, Layer 2's weight is `w2 = 4`, and `error = -2`.                                   
    Using the 3 Partner Rule equations:                                                                                                                                                              
      `grad_b2 = 2 * error`                                                                                                                                                                          
      `grad_w2 = grad_b2 * a1`                                                                                                                                                                       
      `grad_a1 = grad_b2 * w2`                                                                                                                                                                       
    What are the numbers for `grad_b2`, `grad_w2`, and `grad_a1`?                                                                                                                                    
    === END STATE ===